#!/usr/bin/env python3
"""
GTMplots_v13_NC.py
==================

Simplified tsunami hazard-curve summation, curve plotting and map plotting.
This is an attemp to use netcdf formats, but most updated has been done by Valentina M.

Workflow
--------
1) NETCDF MATRIX + SUM
   - Discover the raw CSVs once and build one NetCDF matrix per model.
   - Matrix layout: record x mih_threshold x statistic.
   - Records are grouped by POI and source file names are retained.
   - Sum the 24 rate/statistic columns independently from the NetCDF matrix.
   - Keep mih_thresholds unchanged.
   - Write one *_summed_hc.csv per POI (same output format as v13).

2) CURVES
   - Plot non-GL and GL separately.
   - Supports the "rate" family and the "variable_mu" family.
   - Main curve = mean; optional median and 16/84 percentiles.

3) MAPS
   - For each model, separately for non-GL and GL:
       * PoE at selected MIH thresholds
       * MIH at selected return periods
   - The same products can be generated for rate and variable_mu.

4) COMPARISON MAPS
   - Davies_FAUS vs Davies_VAUS vs Davies_HS.
   - Non-GL and GL are always kept separate.
   - Three model panels use a common color scale for each metric.

Usage
-----
All settings live in the YAML file; the command line only selects stages.

    python3 GTMplots_v13_NC.py --config config_v13.yaml                 # all stages
    python3 GTMplots_v13_NC.py --config config_v13.yaml \
        --convert-nc-only                                             # build NetCDF matrices only
    python3 GTMplots_v13_NC.py --config config_v13.yaml \
        --skip-nc-conversion --skip-curves --skip-maps                # SUM from existing NetCDF

Colormap (plotting.maps.height_colormap) and map tick spacing
(plotting.map_ticks) are set in YAML. imola and roma are supported
explicitly; other Crameri names (e.g. batlow) work if cmcrameri is installed.

POI coordinate CSV
------------------
Headerless, positional columns:
    col 0 = longitude, col 1 = latitude, col 2 = POI id, col 3 = ignored
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from netCDF4 import Dataset
except ImportError as exc:
    raise SystemExit(
        "netCDF4 is required for GTMplots_v13_NC.py. Install it with: pip install netCDF4"
    ) from exc
from matplotlib.ticker import MultipleLocator, NullFormatter
from matplotlib.colors import TwoSlopeNorm

try:
    import yaml
except ImportError as exc:
    raise SystemExit(
        "PyYAML is required. Install it with: pip install pyyaml"
    ) from exc

try:
    from mpl_toolkits.basemap import Basemap
    HAS_BASEMAP = True
except Exception:
    Basemap = None
    HAS_BASEMAP = False


# =============================================================================
# EXACT CSV STRUCTURE
# =============================================================================

X_COLUMN = "mih_thresholds"

RATE_COLUMNS = {
    "mean": "rate_annual",
    "upper_ci": "rate_annual_upper_ci",
    "lower_ci": "rate_annual_lower_ci",
    "median": "rate_annual_median",
    "p16": "rate_annual_16pc",
    "p84": "rate_annual_84pc",
}

VARIABLE_MU_COLUMNS = {
    "mean": "variable_mu_rate_annual",
    "upper_ci": "variable_mu_rate_annual_upper_ci",
    "lower_ci": "variable_mu_rate_annual_lower_ci",
    "median": "variable_mu_rate_annual_median",
    "p16": "variable_mu_rate_annual_16pc",
    "p84": "variable_mu_rate_annual_84pc",
}

GL_SUFFIX = "_gl"


def make_gl_columns(columns: dict[str, str]) -> dict[str, str]:
    return {k: f"{v}{GL_SUFFIX}" for k, v in columns.items()}


ALL_COLUMNS = (
    [X_COLUMN]
    + list(RATE_COLUMNS.values())
    + list(make_gl_columns(RATE_COLUMNS).values())
    + list(VARIABLE_MU_COLUMNS.values())
    + list(make_gl_columns(VARIABLE_MU_COLUMNS).values())
)

# Model display names requested by the user.
MODEL_ORDER = ["Davies_FAUS", "Davies_VAUS", "Davies_HS"]


# =============================================================================
# SMALL HELPERS
# =============================================================================

def safe_name(value) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def normalize_poi(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    value = str(value).strip()
    return value if value else None


MODEL_DISPLAY = {
    "Davies_FAUS": "AU-PTHA FAUS",
    "Davies_VAUS": "AU-PTHA VAUS",
    "Davies_HS": "AU-PTHA HS",
}
MODEL_FILE_TAG = {
    "Davies_FAUS": "AU_PTHA_FAUS",
    "Davies_VAUS": "AU_PTHA_VAUS",
    "Davies_HS": "AU_PTHA_HS",
}
COMPARISON_FILE_TAG = "AU_PTHA_VAUS_FAUS_HS"

def model_display(model: str) -> str:
    return MODEL_DISPLAY.get(model, model)

def model_file_tag(model: str) -> str:
    return MODEL_FILE_TAG.get(model, safe_name(model))


def parse_model_dirs(items: list[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(
                f"--model-dir must be MODEL=/path, got: {item}"
            )
        name, path = item.split("=", 1)
        name = name.strip()
        path = Path(path).expanduser().resolve()
        if not name:
            raise ValueError(f"Empty model name in: {item}")
        if not path.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {path}")
        out[name] = path
    return out


def find_csvs(model_dir: Path) -> list[Path]:
    """Find raw CSVs recursively, excluding our generated summed files."""
    return sorted(
        p for p in model_dir.rglob("*.csv")
        if "_summed_hc" not in p.name
    )


def get_poi(df: pd.DataFrame, path: Path, allowed_pois=None) -> str:
    """
    Return the POI identifier used for aggregation.

    Priority:
      1) an explicit POI field in the source CSV;
      2) an exact filename/stem match against the authoritative POI list;
      3) a filename substring match against that POI list (longest match wins).

    The coordinate/POI CSV is authoritative when supplied, so subduction names
    are never used as POI identifiers merely because they appear in a path.
    """
    for col in ("poi", "POI", "Poi", "ID", "id"):
        if col in df.columns and len(df):
            value = normalize_poi(df[col].iloc[0])
            # If the source explicitly declares a POI, trust that field.
            # Never replace a non-selected POI with a subduction/path name.
            return value if value and (allowed_pois is None or value in allowed_pois) else None

    stem = path.stem.replace("_summed_hc", "")
    if allowed_pois:
        if stem in allowed_pois:
            return stem
        matches = [poi for poi in allowed_pois if poi and poi in stem]
        if matches:
            return max(matches, key=len)
        return None

    return stem

def numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


# =============================================================================
# 1. SUMMATION
# =============================================================================

def validate_columns(df: pd.DataFrame, path: Path) -> list[str]:
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        print(
            f"[WARN] {path.name}: missing {len(missing)} expected columns; "
            f"those columns will not be summed."
        )
    return missing


def _read_raw_csv_for_matrix(
    path: Path,
    n_thresholds: int | None = None,
    threshold_ref: np.ndarray | None = None,
):
    """Read one raw hazard CSV into the NetCDF matrix representation."""
    header = pd.read_csv(path, nrows=0)
    if X_COLUMN not in header.columns:
        return None, None, "missing_threshold_column"

    available = [c for c in ALL_COLUMNS if c in header.columns]
    df = pd.read_csv(path, usecols=available)
    for c in available:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    x = df[X_COLUMN].to_numpy(float)
    if n_thresholds is not None:
        if len(x) != n_thresholds:
            return None, None, "threshold_length_mismatch"
        if not np.allclose(
            threshold_ref, x, equal_nan=True, rtol=1e-10, atol=1e-12
        ):
            return None, None, "threshold_value_mismatch"

    data = np.full(
        (len(x), len(ALL_COLUMNS) - 1),
        np.nan,
        dtype=np.float64,
    )
    for j, col in enumerate(ALL_COLUMNS[1:]):
        if col in df.columns:
            data[:, j] = df[col].to_numpy(float)

    return x, data, None


def _group_raw_files_by_poi(model: str, model_dir: Path, allowed_pois=None):
    """Discover raw files and group them by the authoritative POI list."""
    files = find_csvs(model_dir)
    if not files:
        raise FileNotFoundError(f"No raw CSV files found in {model_dir}")

    grouped: dict[str, list[Path]] = defaultdict(list)
    n_inspected = 0

    for path in files:
        n_inspected += 1
        try:
            header = pd.read_csv(path, nrows=0)
            if X_COLUMN not in header.columns:
                continue
            poi_cols = [
                c for c in ["poi", "POI", "Poi", "ID", "id"]
                if c in header.columns
            ]
            df0 = pd.read_csv(path, usecols=poi_cols) if poi_cols else pd.DataFrame()
            poi = get_poi(df0, path, allowed_pois=allowed_pois)
            if poi is not None:
                grouped[poi].append(path)
        except Exception as exc:
            print(f"[WARN] cannot inspect {path}: {exc}")

    if not grouped:
        raise RuntimeError(
            f"No usable CSVs found for {model} among the selected POIs"
        )

    for poi in grouped:
        grouped[poi] = sorted(grouped[poi])

    print(
        f"[NC DISCOVERY] {model}: inspected {n_inspected:,} CSVs -> "
        f"{len(grouped):,} POIs"
    )
    return grouped


def build_netcdf_matrix(
    model: str,
    model_dir: Path,
    nc_path: Path,
    allowed_pois=None,
    compression: int = 4,
    chunk_records: int = 64,
) -> Path:
    """Convert raw CSVs to one compressed NetCDF matrix for a model.

    Matrix layout:
        data(record, mih_threshold, statistic)

    Records are grouped by POI. The later SUM stage therefore reads one
    contiguous matrix block per POI instead of opening/parsing source CSVs.
    """
    grouped = _group_raw_files_by_poi(model, model_dir, allowed_pois=allowed_pois)
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = nc_path.with_suffix(nc_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    poi_ids = sorted(grouped)
    total_records = sum(len(v) for v in grouped.values())

    threshold_ref = None
    n_thresholds = None
    for poi in poi_ids:
        for path in grouped[poi]:
            try:
                x, _, err = _read_raw_csv_for_matrix(path)
                if err is None and x is not None and len(x) > 0:
                    threshold_ref = x
                    n_thresholds = len(x)
                    break
            except Exception:
                pass
        if threshold_ref is not None:
            break

    if threshold_ref is None:
        raise RuntimeError(f"No valid hazard-curve CSV found for {model}")

    print(
        f"[NC BUILD] {model}: {total_records:,} source records, "
        f"{len(poi_ids):,} POIs, {n_thresholds:,} thresholds"
    )

    ds = Dataset(tmp_path, "w", format="NETCDF4")
    try:
        ds.createDimension("poi", len(poi_ids))
        ds.createDimension("record", None)  # unlimited: only valid records written
        ds.createDimension("mih_threshold", n_thresholds)
        ds.createDimension("statistic", len(ALL_COLUMNS) - 1)

        poi_var = ds.createVariable("poi_id", str, ("poi",))
        poi_var[:] = np.asarray(poi_ids, dtype=object)

        threshold_var = ds.createVariable("mih_thresholds", "f8", ("mih_threshold",))
        threshold_var[:] = threshold_ref
        threshold_var.setncattr("units", "m")

        stat_var = ds.createVariable("statistic_name", str, ("statistic",))
        stat_var[:] = np.asarray(ALL_COLUMNS[1:], dtype=object)

        start_var = ds.createVariable("record_start", "i8", ("poi",))
        count_var = ds.createVariable("record_count", "i4", ("poi",))
        source_var = ds.createVariable("source_file", str, ("record",))

        data_var = ds.createVariable(
            "data",
            "f8",
            ("record", "mih_threshold", "statistic"),
            zlib=True,
            complevel=max(0, min(int(compression), 9)),
            chunksizes=(max(1, int(chunk_records)), n_thresholds, len(ALL_COLUMNS) - 1),
            fill_value=np.nan,
        )
        data_var.setncattr(
            "description",
            "Raw hazard-curve statistics before summation; NaN means the source CSV did not provide that statistic.",
        )

        ds.setncattr("format", "GTMplots_v13_NC")
        ds.setncattr("model", model)
        ds.setncattr("source_directory", str(model_dir))
        ds.setncattr("n_pois", len(poi_ids))
        ds.setncattr("n_statistics", len(ALL_COLUMNS) - 1)

        record_pos = 0
        skipped_threshold = 0
        skipped_bad = 0

        for ipoi, poi in enumerate(poi_ids):
            start_record = record_pos
            used_for_poi = 0

            for path in grouped[poi]:
                try:
                    x, data, err = _read_raw_csv_for_matrix(
                        path,
                        n_thresholds=n_thresholds,
                        threshold_ref=threshold_ref,
                    )
                    if err is not None:
                        if err.startswith("threshold_"):
                            skipped_threshold += 1
                        else:
                            skipped_bad += 1
                        continue

                    data_var[record_pos, :, :] = data
                    source_var[record_pos] = str(path.relative_to(model_dir))
                    record_pos += 1
                    used_for_poi += 1

                except Exception as exc:
                    skipped_bad += 1
                    print(f"[WARN] {model}/{poi}: skipped {path.name}: {exc}")

            start_var[ipoi] = start_record
            count_var[ipoi] = used_for_poi

            if (ipoi + 1) % 500 == 0 or ipoi + 1 == len(poi_ids):
                print(
                    f"[NC BUILD] {model}: POI {ipoi + 1:,}/{len(poi_ids):,} | "
                    f"records {record_pos:,}"
                )

        ds.setncattr("records_written", record_pos)
        ds.setncattr("records_skipped_threshold_mismatch", skipped_threshold)
        ds.setncattr("records_skipped_bad", skipped_bad)
        ds.sync()
    finally:
        ds.close()

    if nc_path.exists():
        nc_path.unlink()
    tmp_path.replace(nc_path)
    print(f"[NC BUILD DONE] {nc_path}")
    return nc_path


def sum_model_from_netcdf(model: str, nc_path: Path, output_dir: Path) -> pd.DataFrame:
    """Sum the NetCDF matrix by POI and write the same v13 summed CSVs."""
    model_out = output_dir / "summed_curves" / safe_name(model)
    model_out.mkdir(parents=True, exist_ok=True)

    ds = Dataset(nc_path, "r")
    try:
        poi_ids = [str(v) for v in ds.variables["poi_id"][:]]
        thresholds = np.asarray(ds.variables["mih_thresholds"][:], dtype=float)
        starts = np.asarray(ds.variables["record_start"][:], dtype=np.int64)
        counts = np.asarray(ds.variables["record_count"][:], dtype=np.int64)
        data_var = ds.variables["data"]

        summary_rows = []
        n_pois = len(poi_ids)

        for ipoi, poi in enumerate(poi_ids):
            start = int(starts[ipoi])
            count = int(counts[ipoi])
            if count <= 0:
                continue

            block = np.asarray(data_var[start:start + count, :, :], dtype=float)
            finite_count = np.sum(np.isfinite(block), axis=0)
            summed = np.nansum(block, axis=0)
            # Match v13 behavior: a column missing from every source file stays NaN.
            summed[finite_count == 0] = np.nan

            out = pd.DataFrame({X_COLUMN: thresholds})
            for j, col in enumerate(ALL_COLUMNS[1:]):
                out[col] = summed[:, j]
            out.insert(0, "poi", poi)

            out_file = model_out / f"{safe_name(poi)}_summed_hc.csv"
            out.to_csv(out_file, index=False)
            summary_rows.append({
                "model": model,
                "poi": poi,
                "n_files_used": count,
                "output_file": str(out_file),
            })

            if (ipoi + 1) % 500 == 0 or ipoi + 1 == n_pois:
                print(f"[SUM-NC] {model}: POI {ipoi + 1:,}/{n_pois:,}")

        summary = pd.DataFrame(summary_rows)
        summary.to_csv(
            output_dir / "summed_curves" / f"{safe_name(model)}_summation_summary.csv",
            index=False,
        )
        print(
            f"[SUM-NC DONE] {model}: {len(summary_rows):,} POIs -> {model_out}"
        )
        return summary
    finally:
        ds.close()


def run_netcdf_summation(
    models: dict[str, Path],
    outdir: Path,
    allowed_pois=None,
    rebuild_nc: bool = False,
    skip_nc_conversion: bool = False,
    compression: int = 4,
    chunk_records: int = 64,
) -> None:
    """Ensure one NetCDF matrix per model, then sum from the matrices."""
    nc_dir = outdir / "netcdf_matrix"
    nc_dir.mkdir(parents=True, exist_ok=True)

    for model, model_dir in models.items():
        nc_path = nc_dir / f"{safe_name(model)}_raw_matrix.nc"

        if rebuild_nc:
            if nc_path.exists():
                nc_path.unlink()
            print(f"[NC] Rebuilding {nc_path}")
            build_netcdf_matrix(
                model, model_dir, nc_path,
                allowed_pois=allowed_pois,
                compression=compression,
                chunk_records=chunk_records,
            )
        elif not nc_path.exists():
            if skip_nc_conversion:
                raise FileNotFoundError(
                    f"NetCDF matrix not found for {model}: {nc_path}. "
                    "Remove --skip-nc-conversion for the first run."
                )
            build_netcdf_matrix(
                model, model_dir, nc_path,
                allowed_pois=allowed_pois,
                compression=compression,
                chunk_records=chunk_records,
            )
        else:
            print(f"[NC] Reusing existing matrix: {nc_path}")

        sum_model_from_netcdf(model, nc_path, outdir)


def run_summation(models: dict[str, Path], outdir: Path, allowed_pois=None) -> None:
    """Compatibility wrapper: NetCDF-backed summation."""
    run_netcdf_summation(models, outdir, allowed_pois=allowed_pois)


# =============================================================================
# CURVES
# =============================================================================

def family_columns(family: str, gl: bool) -> dict[str, str]:
    if family == "rate":
        base = RATE_COLUMNS
    elif family == "variable_mu":
        base = VARIABLE_MU_COLUMNS
    else:
        raise ValueError(f"Unknown family: {family}")

    return make_gl_columns(base) if gl else base


def read_summed_curves(model_dir: Path) -> list[Path]:
    return sorted(model_dir.glob("*_summed_hc.csv"))


def plot_curve_file(
    path: Path, output_dir: Path, model: str, family: str, gl: bool,
    dpi: int = 300, exposure_years: float = 50.0, curve_cfg: dict | None = None,
    diagnostic_rows: list | None = None,
) -> None:
    """Plot all six statistics for one family and GL/non-GL branch."""
    df=pd.read_csv(path)
    cols=family_columns(family,gl)
    if X_COLUMN not in df.columns:
        return
    x=numeric_series(df,X_COLUMN).to_numpy(float)
    valid_x=np.isfinite(x)&(x>0)
    if valid_x.sum()<2:
        return
    order=np.argsort(x[valid_x]); xp=x[valid_x][order]

    curves={k:(numeric_series(df,c).to_numpy(float) if c in df.columns else None) for k,c in cols.items()}
    poi=(normalize_poi(df["poi"].iloc[0]) if "poi" in df.columns and len(df) else path.stem.replace("_summed_hc",""))
    poi=poi or path.stem.replace("_summed_hc","")

    styles={
      "mean":dict(linewidth=2.5,marker="o",markersize=4.5,label="Mean"),
      "upper_ci":dict(linewidth=1.5,linestyle=":",label="Upper CI"),
      "lower_ci":dict(linewidth=1.5,linestyle=":",label="Lower CI"),
      "median":dict(linewidth=2.0,marker="o",markersize=3.5,linestyle="--",label="Median (p50)"),
      "p16":dict(linewidth=1.7,linestyle="-.",label="p16"),
      "p84":dict(linewidth=1.7,linestyle="-.",label="p84"),
    }
    fig,ax=plt.subplots(figsize=(9.0,6.8))
    plotted=0
    for key in ["mean","upper_ci","lower_ci","median","p16","p84"]:
        y=curves.get(key)
        col=cols.get(key)
        raw_valid=int(np.isfinite(y).sum()) if y is not None else 0
        positive=int((np.isfinite(y)&(y>=0)).sum()) if y is not None else 0
        if y is None:
            poe=np.full_like(xp,np.nan,dtype=float)
        else:
            yy=y[valid_x][order]
            poe=np.full_like(yy,np.nan,dtype=float)
            good=np.isfinite(yy)&(yy>=0)
            poe[good]=1.0-np.exp(-yy[good]*exposure_years)
        good=np.isfinite(poe)&(poe>0)&(poe<1)
        nplot=int(good.sum())
        if nplot>=2:
            ax.plot(xp[good],poe[good],**styles[key]); plotted+=1
        if diagnostic_rows is not None:
            diagnostic_rows.append({
              "model":model,"poi":poi,"family":family,"green_law":bool(gl),
              "column":col or "MISSING","n_rows":len(df),"n_finite_raw":raw_valid,
              "n_nonnegative_raw":positive,"n_valid_poe":nplot,
              "raw_min":float(np.nanmin(y)) if y is not None and np.isfinite(y).any() else np.nan,
              "raw_max":float(np.nanmax(y)) if y is not None and np.isfinite(y).any() else np.nan,
              "status":"plotted" if nplot>=2 else "not_plotted"
            })
    if plotted==0:
        plt.close(fig); return

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Tsunami Maximum Amplitude (m)",fontsize=13)
    ax.set_ylabel(f"Probability of Exceedance (PoE) in {exposure_years:g} years",fontsize=13)
    ax.grid(True,which="major",linestyle="-",linewidth=0.6,alpha=0.35)
    ax.grid(True,which="minor",linestyle="-",linewidth=0.35,alpha=0.18)
    ax2=ax.twinx()
    arp_ticks=np.array([100,500,1000,2000,5000,10000,20000,50000,100000],dtype=float)
    arp_poe=-np.expm1(-exposure_years/arp_ticks)
    good_ticks=np.isfinite(arp_poe)&(arp_poe>0)&(arp_poe<1)
    ax2.set_yscale("log"); ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(arp_poe[good_ticks]); ax2.set_yticklabels([f"{int(v):,}" for v in arp_ticks[good_ticks]])
    ax2.set_ylabel("Average Return Period (ARP, years)",fontsize=13,rotation=270,labelpad=22)
    handles,labels=ax.get_legend_handles_labels()
    if handles: ax.legend(handles,labels,loc="lower left",fontsize=9,frameon=True)
    output_dir.mkdir(parents=True,exist_ok=True)
    out=output_dir/f"{safe_name(poi)}_{family}_{'gl' if gl else 'non_gl'}.png"
    fig.tight_layout(); fig.savefig(out,dpi=dpi,bbox_inches="tight"); plt.close(fig)

def run_curves(models: dict[str, Path], outdir: Path, families: list[str], dpi: int = 300,
               exposure_years: float = 50.0, green_law_cfg: dict | None = None,
               curve_cfg: dict | None = None, allowed_pois=None) -> None:
    green_law_cfg=green_law_cfg or {}; enabled=green_law_cfg.get("enabled",True)
    make_non_gl=green_law_cfg.get("produce_non_gl",True); make_gl=green_law_cfg.get("produce_gl",True)
    diag=[]
    for model in models:
        summed_dir=outdir/"summed_curves"/safe_name(model)
        files=read_summed_curves(summed_dir)
        if allowed_pois is not None:
            files=[p for p in files if (pd.read_csv(p,nrows=1).get("poi",pd.Series([p.stem.replace("_summed_hc","")])).iloc[0] in allowed_pois)]
        print(f"[CURVES] {model}: plotting {len(files)} selected summed POI curves")
        for family in families:
            for gl in ([False,True] if enabled and make_non_gl and make_gl else ([False] if make_non_gl else ([True] if enabled and make_gl else []))):
                target=outdir/"curves"/("gl" if gl else "non_gl")/family/safe_name(model)
                for path in files:
                    plot_curve_file(path,target,model,family,gl,dpi=dpi,exposure_years=exposure_years,curve_cfg=curve_cfg,diagnostic_rows=diag)
    ddir=outdir/"diagnostics"; ddir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(diag).to_csv(ddir/"curve_diagnostics.csv",index=False)
    print(f"[DIAGNOSTIC] {ddir/'curve_diagnostics.csv'} ({len(diag)} rows)")


# =============================================================================
# MAP CALCULATIONS
# =============================================================================

def rate_to_poe(rate, years: float):
    rate = np.asarray(rate, float)
    rate = np.clip(rate, 0.0, None)
    return 1.0 - np.exp(-rate * years)


def interpolate_log_x(x, y, target):
    """Log-linear interpolation in MIH and rate space."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if valid.sum() < 2 or target <= 0:
        return np.nan

    x = x[valid]
    y = y[valid]
    order = np.argsort(x)
    x, y = x[order], y[order]

    if target < x.min() or target > x.max():
        return np.nan

    return float(
        np.exp(
            np.interp(
                np.log(target),
                np.log(x),
                np.log(y),
            )
        )
    )


def height_at_arp(x, rate, arp):
    """
    Invert an annual exceedance-rate hazard curve to obtain MIH at ARP.

    IMPORTANT:
    - x = tsunami maximum amplitude / MIH thresholds (m)
    - rate = annual exceedance rate (1/year)
    - target rate = 1 / ARP
    - interpolation is performed in LOG(rate) versus LOG(height), matching
      the established diagnostic-map workflow.
    - The rate curve is first ordered by increasing height and made
      physically non-increasing with height to avoid numerical wiggles.
    """
    h = np.asarray(x, dtype=float)
    r = np.asarray(rate, dtype=float)

    valid = (
        np.isfinite(h)
        & np.isfinite(r)
        & (h > 0)
        & (r > 0)
    )
    h = h[valid]
    r = r[valid]

    if len(h) < 2 or not np.isfinite(arp) or arp <= 0:
        return np.nan

    # 1) Height ascending: small tsunami height -> larger exceedance rate.
    order_h = np.argsort(h)
    h = h[order_h]
    r = r[order_h]

    # 2) Collapse duplicated heights conservatively using the largest rate.
    h_unique, inv = np.unique(h, return_inverse=True)
    r_max = np.full(len(h_unique), np.nan, dtype=float)
    for i in range(len(h_unique)):
        r_max[i] = np.nanmax(r[inv == i])
    h = h_unique
    r = r_max

    if len(h) < 2:
        return np.nan

    # 3) Enforce the expected physical behavior:
    #    exceedance rate must not increase with tsunami height.
    r = np.minimum.accumulate(r)

    # 4) Reverse so annual rate is increasing for np.interp.
    r_inc = r[::-1]
    h_for_r = h[::-1]

    # 5) Collapse duplicate rates created by the monotonic envelope.
    #    Keep the largest corresponding height.
    r_unique, idx = np.unique(r_inc, return_index=True)
    h_for_r_unique = h_for_r[idx]

    if len(r_unique) < 2:
        return np.nan

    target_rate = 1.0 / float(arp)

    if target_rate < r_unique.min() or target_rate > r_unique.max():
        # The requested ARP is outside the resolved annual-rate range.
        return np.nan

    # 6) CRITICAL: interpolate in log(rate) AND log(height).
    #    The previous v5/v11 implementation interpolated log(rate) against
    #    linear height, which is not the same inverse hazard interpolation.
    log_h = np.log(h_for_r_unique)
    log_r = np.log(r_unique)

    return float(
        np.exp(
            np.interp(
                np.log(target_rate),
                log_r,
                log_h,
            )
        )
    )


def load_coordinates(path, poi_column="POI", lat_column="lat", lon_column="lon"):
    """
    Read the user's headerless 4-column POI coordinate CSV.

    Column 0 = longitude, column 1 = latitude, column 2 = POI identifier/name,
    column 3 (if present) = extra value and is ignored.

    POI names are treated as opaque identifiers: ID*, Id*, comp*, DART*,
    station/country names, etc. are all handled without special rules.
    """
    import pandas as pd
    df = pd.read_csv(path, header=None)
    if df.shape[1] < 3:
        raise ValueError(
            f"Coordinate CSV must contain at least 3 columns (lon, lat, POI). "
            f"Found {df.shape[1]} columns."
        )
    coords = pd.DataFrame({
        "lon": pd.to_numeric(df.iloc[:, 0], errors="coerce"),
        "lat": pd.to_numeric(df.iloc[:, 1], errors="coerce"),
        "POI": df.iloc[:, 2].astype(str).str.strip(),
    })
    # Keep lowercase aliases because the plotting/map stages use lowercase
    # field names internally.
    coords["poi"] = coords["POI"]
    # Explicit aliases used downstream.
    # (The canonical values are already stored as lon/lat above.)


    bad = coords["lon"].isna() | coords["lat"].isna() | (coords["POI"] == "")
    if bad.any():
        raise ValueError(f"Coordinate CSV contains {int(bad.sum())} invalid rows in columns lon, lat, POI.")
    return coords


def normalize_poi(value):
    """Normalize only surrounding whitespace; do not interpret POI naming conventions."""
    return str(value).strip()

def calculate_metrics(
    model: str,
    summed_dir: Path,
    coordinates: pd.DataFrame,
    family: str,
    gl: bool,
    thresholds: list[float],
    arps: list[float],
    poe_years: float,
) -> pd.DataFrame:

    cols = family_columns(family, gl)
    rows = []

    for path in read_summed_curves(summed_dir):
        df = pd.read_csv(path)
        poi = (
            normalize_poi(df["poi"].iloc[0])
            if "poi" in df.columns and len(df) > 0
            else normalize_poi(path.stem.replace("_summed_hc", ""))
        )

        if poi is None or poi not in set(coordinates["poi"]):
            continue

        if X_COLUMN not in df.columns or cols["mean"] not in df.columns:
            continue

        x = numeric_series(df, X_COLUMN).to_numpy(float)
        mean_rate = numeric_series(df, cols["mean"]).to_numpy(float)

        row = {"poi": poi}

        # PoE maps.
        for threshold in thresholds:
            rate = interpolate_log_x(x, mean_rate, threshold)
            row[f"poe_{poe_years:g}yr_{threshold:g}m"] = (
                rate_to_poe(rate, poe_years)
                if np.isfinite(rate)
                else np.nan
            )

        # ARP maps for mean/median/p16/p84.
        for stat in ("mean", "median", "p16", "p84"):
            col = cols.get(stat)
            if not col or col not in df.columns:
                continue

            rates = numeric_series(df, col).to_numpy(float)

            for arp in arps:
                row[f"mih_{arp:g}yr_{stat}"] = height_at_arp(
                    x, rates, arp
                )

        rows.append(row)

    metrics = pd.DataFrame(rows)

    if metrics.empty:
        return metrics

    return coordinates.merge(metrics, on="poi", how="left")


# =============================================================================
# MAP DRAWING
# =============================================================================

def _map_extent(cfg):
    """Read the YAML nested plotting.map_extent block, with Pacific defaults."""
    ext = yaml_get(cfg, "plotting", "map_extent", default={}) or {}
    return (
        float(ext.get("xmin", 0.0)),
        float(ext.get("xmax", 360.0)),
        float(ext.get("ymin", -75.0)),
        float(ext.get("ymax", 75.0)),
    )


def _map_ticks(cfg):
    """Read YAML plotting.map_ticks (degrees)."""
    t = yaml_get(cfg, "plotting", "map_ticks", default={}) or {}
    return (
        float(t.get("lon_major_deg", 30)),
        float(t.get("lat_major_deg", 15)),
        float(t.get("lon_minor_deg", 10)),
        float(t.get("lat_minor_deg", 5)),
    )


def _lon0360(values):
    """Normalize longitudes to the Pacific-centered 0..360 domain."""
    arr = np.asarray(values, dtype=float)
    return np.mod(arr, 360.0)


def add_basemap(ax, cfg):
    lon_min, lon_max, lat_min, lat_max = _map_extent(cfg)

    # Tick spacing from YAML plotting.map_ticks (defaults 30/15 major,
    # 10/5 minor). Minor ticks are subtle and unlabeled.
    lon_step, lat_step, lon_minor, lat_minor = _map_ticks(cfg)
    lon_major = np.arange(0, 361, lon_step)
    lat_major = np.arange(
        np.ceil(lat_min / lat_step) * lat_step,
        np.floor(lat_max / lat_step) * lat_step + 1e-9,
        lat_step,
    )

    def lon_label(v):
        v = float(v)
        if abs(v) < 1e-9:
            return "0°"
        if abs(v - 180.0) < 1e-9:
            return "180°"
        if abs(v - 360.0) < 1e-9:
            return ""
        if v < 180:
            return f"{int(v)}°E"
        return f"{int(360 - v)}°W"

    def lat_label(v):
        v = float(v)
        if abs(v) < 1e-9:
            return "0°"
        if v > 0:
            return f"{int(v)}°N"
        return f"{int(abs(v))}°S"

    if not HAS_BASEMAP:
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_xticks(lon_major)
        ax.set_xticklabels([lon_label(v) for v in lon_major], fontsize=8)
        ax.set_yticks(lat_major)
        ax.set_yticklabels([lat_label(v) for v in lat_major], fontsize=8)
        ax.xaxis.set_minor_locator(MultipleLocator(lon_minor))
        ax.yaxis.set_minor_locator(MultipleLocator(lat_minor))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="major", length=4, width=0.7, direction="out")
        ax.tick_params(which="minor", length=2.5, width=0.45, direction="out")
        ax.grid(True, which="major", linestyle=":", linewidth=0.35, alpha=0.45)
        ax.set_xlabel("")
        ax.set_ylabel("")
        return None

    m = Basemap(
        projection="cyl",
        llcrnrlon=lon_min,
        urcrnrlon=lon_max,
        llcrnrlat=lat_min,
        urcrnrlat=lat_max,
        resolution="c",
        ax=ax,
    )

    m.drawmapboundary(fill_color="white", linewidth=0.0)
    m.fillcontinents(color="#e6e6e6", lake_color="white", zorder=1)
    m.drawcoastlines(color="#777777", linewidth=0.35, zorder=2)
    m.drawcountries(color="#999999", linewidth=0.25, zorder=2)

    # Major graticule only. Labels are supplied by the Matplotlib frame,
    # allowing clean USGS-like 10° minor ticks without minor gridlines.
    m.drawparallels(
        lat_major,
        color="#d9d9d9",
        linewidth=0.35,
        dashes=[1, 0],
        labels=[0, 0, 0, 0],
        zorder=0,
    )
    m.drawmeridians(
        lon_major,
        color="#d9d9d9",
        linewidth=0.35,
        dashes=[1, 0],
        labels=[0, 0, 0, 0],
        zorder=0,
    )

    # Clean geographic frame: major labels + unlabeled 10° minor ticks.
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)

    major_lon_visible = lon_major[
        (lon_major >= lon_min) & (lon_major <= lon_max)
    ]
    major_lat_visible = lat_major[
        (lat_major >= lat_min) & (lat_major <= lat_max)
    ]

    ax.set_xticks(major_lon_visible)
    ax.set_xticklabels([lon_label(v) for v in major_lon_visible], fontsize=8)
    ax.set_yticks(major_lat_visible)
    ax.set_yticklabels([lat_label(v) for v in major_lat_visible], fontsize=8)

    ax.xaxis.set_minor_locator(MultipleLocator(lon_minor))
    ax.yaxis.set_minor_locator(MultipleLocator(lat_minor))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.tick_params(which="major", length=4, width=0.7, direction="out")
    ax.tick_params(which="minor", length=2.5, width=0.45, direction="out")

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_edgecolor("#555555")

    return m


def add_pacific_label(ax, m):
    """Add a subtle Pacific Ocean label, as in the original map workflow."""
    lon, lat = -155.0, 5.0
    lon = float(_lon0360([lon])[0])
    if m is not None:
        x, y = m(lon, lat)
    else:
        x, y = lon, lat
    ax.text(
        x, y, "PACIFIC OCEAN",
        fontsize=13,
        color="#9a9a9a",
        alpha=0.75,
        ha="center",
        va="center",
        zorder=2,
    )


def _map_cfg(cfg):
    return yaml_get(cfg, "plotting", "maps", default={}) or {}


def _height_norm(cfg):
    """Logarithmic tsunami-height scale; zero/NaN are plotted separately."""
    from matplotlib.colors import LogNorm
    mp = _map_cfg(cfg)
    vmin = float(mp.get("height_vmin_m", 0.1))
    vmax = float(mp.get("height_vmax_m", 10.0))
    if vmin <= 0:
        vmin = 0.1
    return LogNorm(vmin=vmin, vmax=vmax)


def _poe_to_arp(poe, years):
    """Convert PoE over an exposure period to equivalent Average Return Period."""
    poe = np.asarray(poe, dtype=float)
    poe = np.clip(poe, 1e-12, 1.0 - 1e-12)
    years = float(years)
    rate = -np.log1p(-poe) / years
    return 1.0 / rate


def _height_cmap(cfg):
    """Discrete tsunami-amplitude colormap.

    Crameri ``imola`` and ``roma`` are supported explicitly. Any other
    colormap named in YAML (e.g. ``viridis`` or ``jet``) is passed to
    Matplotlib, so the palette remains user-configurable. Other Crameri
    maps also work when cmcrameri is installed.
    """
    from matplotlib.colors import ListedColormap

    mp = _map_cfg(cfg)
    requested = str(mp.get("height_colormap", "imola")).lower()
    n = int(mp.get("height_discrete_levels", 10))
    n = max(5, min(n, 20))

    # Explicit Crameri choices requested for this version; also allow any
    # other Crameri palette if the user names one in YAML.
    if requested in {"imola", "roma"}:
        try:
            from cmcrameri import cm as cmc
            base = getattr(cmc, requested)
        except Exception as exc:
            raise ImportError(
                f"Crameri colormap '{requested}' requires cmcrameri. "
                "Install with: pip install cmcrameri"
            ) from exc
    else:
        try:
            base = plt.get_cmap(requested)
        except Exception:
            # If a different Crameri palette is explicitly supplied in YAML,
            # try cmcrameri before falling back to viridis.
            try:
                from cmcrameri import cm as cmc
                base = getattr(cmc, requested)
            except Exception:
                print(f"[WARNING] Colormap '{requested}' not found "
                      "(install cmcrameri?); using viridis.")
                base = plt.get_cmap("viridis")

    return ListedColormap(base(np.linspace(0.03, 0.97, n)))

def _poe_cmap(cfg):
    requested = str(_map_cfg(cfg).get("poe_colormap", "viridis")).lower()
    try:
        return plt.get_cmap(requested)
    except Exception:
        return plt.get_cmap("viridis")

def _poe_norm(cfg):
    from matplotlib.colors import LogNorm
    mp = _map_cfg(cfg)
    return LogNorm(
        vmin=float(mp.get("poe_vmin", 1e-4)),
        vmax=float(mp.get("poe_vmax", 1.0)),
    )


def plot_metric_map(
    df: pd.DataFrame,
    column: str,
    title: str,
    output: Path,
    cfg: dict,
    vmin=None,
    vmax=None,
    metric_type="height",
    stat_label=None,
):
    if column not in df.columns:
        return

    values = pd.to_numeric(df[column], errors="coerce")
    d = df.copy()
    d[column] = values
    if d.empty:
        return

    fig, ax = plt.subplots(figsize=(11.7, 7.2))
    m = add_basemap(ax, cfg)
    add_pacific_label(ax, m)

    x = _lon0360(d["lon"].to_numpy(float))
    y = d["lat"].to_numpy(float)
    vals = d[column].to_numpy(float)

    if m is not None:
        xx, yy = m(x, y)
    else:
        xx, yy = x, y

    finite = np.isfinite(vals)
    if not finite.any():
        plt.close(fig)
        return

    mp = _map_cfg(cfg)
    scatter_size = float(mp.get("scatter_size", 24))
    zero_point_size = float(mp.get("zero_point_size", 14))
    positive = (vals > 0) & finite
    zero = (vals == 0) & finite
    missing = ~finite

    # All coordinate POIs remain visible: zero = transparent/open circle;
    # NaN = transparent/open circle with dashed outline.
    if zero.any():
        ax.scatter(
            xx[zero], yy[zero], s=zero_point_size, facecolors="none",
            edgecolors="black", linewidths=0.8, zorder=6,
        )
    if missing.any():
        ax.scatter(
            xx[missing], yy[missing], s=zero_point_size, facecolors="none",
            edgecolors="black", linewidths=0.65, linestyle=(0, (2, 2)),
            zorder=6,
        )

    if metric_type == "height":
        cmap = _height_cmap(cfg)
        norm = _height_norm(cfg)
        plot_vals = np.clip(vals[positive], norm.vmin, norm.vmax)
        cbar_label = (
            f"Tsunami Maximum Amplitude (m) — {stat_label}"
            if stat_label else "Tsunami Maximum Amplitude (m)"
        )
    else:
        cmap = _poe_cmap(cfg)
        norm = _poe_norm(cfg)
        plot_vals = np.clip(vals[positive], norm.vmin, norm.vmax)
        cbar_label = "Probability of Exceedance (PoE)"

    if positive.any():
        sc = ax.scatter(
            xx[positive], yy[positive],
            c=plot_vals,
            s=scatter_size,
            cmap=cmap,
            norm=norm,
            edgecolors="black",
            linewidths=0.12,
            zorder=5,
        )

        cb = fig.colorbar(
            sc, ax=ax, orientation="horizontal",
            fraction=0.055, pad=0.13, aspect=45
        )
        cb.set_label(cbar_label, fontsize=9)
        if metric_type == "height":
            hticks = np.asarray(_map_cfg(cfg).get(
                "height_colorbar_ticks_m", [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10]
            ), dtype=float)
            hticks = hticks[(hticks >= norm.vmin) & (hticks <= norm.vmax)]
            if len(hticks):
                cb.set_ticks(hticks)
                cb.ax.set_xscale("log")
        cb.ax.tick_params(labelsize=8)

        # For PoE maps, show the equivalent Average Return Period (ARP)
        # on a second scale above the same colorbar.
        if metric_type == "poe":
            ticks = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
            ticks = ticks[
                (ticks >= norm.vmin) & (ticks <= norm.vmax)
            ]
            if len(ticks):
                cb.set_ticks(ticks)
                cb.ax.set_xscale("log")
                arp = _poe_to_arp(
                    ticks,
                    cfg.get("hazard", {}).get("exposure_period_years",
                                              cfg.get("poe_years", 50)),
                )
                top = cb.ax.secondary_xaxis("top")
                top.set_xscale("log")
                top.set_xticks(ticks)
                top.set_xticklabels([
                    f"{v:.0f}" if np.isfinite(v) and v >= 10 else
                    (f"{v:.1f}" if np.isfinite(v) else "∞")
                    for v in arp
                ])
                top.set_xlabel(
                    "Average Return Period (ARP, years)",
                    fontsize=9,
                    labelpad=5,
                )
                top.tick_params(labelsize=8)

    # Coordinate labels are carried by the map frame/graticule, USGS style.
    ax.set_xlabel("")
    ax.set_ylabel("")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=int(cfg.get("plotting", {}).get("dpi", 300)), bbox_inches="tight")
    plt.close(fig)


def run_single_model_maps(
    model: str,
    metrics: pd.DataFrame,
    outdir: Path,
    family: str,
    gl: bool,
    thresholds: list[float],
    arps: list[float],
    cfg: dict,
):
    gl_label = "gl" if gl else "non_gl"
    base = outdir / "maps" / gl_label / family / safe_name(model)

    for threshold in thresholds:
        col = f"poe_{cfg['poe_years']:g}yr_{threshold:g}m"
        plot_metric_map(
            metrics,
            col,
            f"PoE in {cfg['poe_years']:g} yr at Tsunami Maximum Amplitude = {threshold:g} m — {model}",
            base / f"{model_file_tag(model)}_PoE_{cfg['poe_years']:g}yr_{threshold:g}m.png",
            cfg,
            metric_type="poe",
        )

    for arp in arps:
        for stat in ("mean", "median", "p16", "p84"):
            col = f"mih_{arp:g}yr_{stat}"
            if col not in metrics.columns:
                continue
            plot_metric_map(
                metrics,
                col,
                f"Tsunami Maximum Amplitude at Average Return Period (ARP) = {arp:g} yr — {stat} — {model}",
                base / f"{model_file_tag(model)}_{arp:g}yr_{stat}.png",
                cfg,
                metric_type="height",
                stat_label=stat,
            )


# =============================================================================
# 3 MODEL COMPARISON MAPS
# =============================================================================

def plot_three_model_comparison(
    metric_tables: dict[str, pd.DataFrame],
    column: str,
    title: str,
    output: Path,
    cfg: dict,
    metric_type="height",
):
    """Three-model comparison map with a clean, centered publication layout.

    IMPORTANT: this function changes presentation only. The metric tables,
    values, and comparison calculations are left untouched.
    """
    models_cfg = _map_cfg(cfg).get(
        "comparison_models",
        ["Davies_FAUS", "Davies_VAUS", "Davies_HS"],
    )
    models = [m for m in models_cfg if m in metric_tables]
    if len(models) < 2:
        return

    # ------------------------------------------------------------
    # Compact, centered three-panel layout.
    # ------------------------------------------------------------
    fig, axes = plt.subplots(
        1, len(models),
        figsize=(13.8, 5.25),
        squeeze=False,
    )
    axes = axes[0]

    # Reserve a dedicated lower band for the shared colorbar so it can
    # never cover map coordinates/ticks.
    fig.subplots_adjust(
        left=0.035,
        right=0.985,
        top=0.77,
        bottom=0.25,
        wspace=0.075,
    )


    sc = None
    norm = None
    cbar_label = ""

    if metric_type == "height":
        norm = _height_norm(cfg)
        cmap = _height_cmap(cfg)
        cbar_label = "Tsunami Maximum Amplitude (m)"
    else:
        norm = _poe_norm(cfg)
        cmap = _poe_cmap(cfg)
        cbar_label = "Probability of Exceedance (PoE)"

    for ax, model in zip(axes, models):
        df = metric_tables[model]
        if column not in df.columns:
            ax.set_visible(False)
            continue

        d = df[["lon", "lat", column]].copy()
        d[column] = pd.to_numeric(d[column], errors="coerce")
        if d.empty:
            ax.set_visible(False)
            continue

        m = add_basemap(ax, cfg)
        add_pacific_label(ax, m)

        x = _lon0360(d["lon"].to_numpy(float))
        y = d["lat"].to_numpy(float)
        vals = d[column].to_numpy(float)
        xx, yy = m(x, y) if m is not None else (x, y)

        finite = np.isfinite(vals)
        positive = (vals > 0) & finite
        zero = (vals == 0) & finite
        missing = ~finite

        if zero.any():
            ax.scatter(
                xx[zero], yy[zero], s=14, facecolors="none",
                edgecolors="black", linewidths=0.8, zorder=6,
            )
        if missing.any():
            ax.scatter(
                xx[missing], yy[missing], s=14, facecolors="none",
                edgecolors="black", linewidths=0.65, linestyle=(0, (2, 2)),
                zorder=6,
            )

        if positive.any():
            sc = ax.scatter(
                xx[positive], yy[positive],
                c=np.clip(vals[positive], norm.vmin, norm.vmax),
                s=22, cmap=cmap, norm=norm,
                edgecolors="black", linewidths=0.10, zorder=5,
            )

        ax.set_xlabel("")
        ax.set_ylabel("")
        # Model titles are shown only on the three-panel comparison maps.
        # There is intentionally no overall figure title.
        ax.set_title(model_display(model), fontsize=12, fontweight="normal", pad=3)

    # ------------------------------------------------------------
    # One centered shared colorbar in the reserved lower band.
    # ------------------------------------------------------------
    if sc is not None:
        cbar_ax = fig.add_axes([0.135, 0.125, 0.73, 0.055])
        cbar = fig.colorbar(sc, cax=cbar_ax, orientation="horizontal")
        cbar.set_label(cbar_label, fontsize=9, labelpad=4)
        if metric_type == "height":
            hticks = np.asarray(_map_cfg(cfg).get(
                "height_colorbar_ticks_m", [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10]
            ), dtype=float)
            hticks = hticks[(hticks >= norm.vmin) & (hticks <= norm.vmax)]
            if len(hticks):
                cbar.set_ticks(hticks)
                cbar.ax.set_xscale("log")
        cbar.ax.tick_params(labelsize=8, length=3)

        # PoE maps: ARP on top, PoE below, sharing exactly the same color scale.
        if metric_type == "poe":
            ticks = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
            ticks = ticks[(ticks >= norm.vmin) & (ticks <= norm.vmax)]
            if len(ticks):
                cbar.set_ticks(ticks)
                cbar.ax.set_xscale("log")

                exposure = float(
                    cfg.get("hazard", {}).get(
                        "exposure_period_years",
                        cfg.get("poe_years", 50),
                    )
                )
                arp = _poe_to_arp(ticks, exposure)

                top = cbar.ax.secondary_xaxis("top")
                top.set_xscale("log")
                top.set_xticks(ticks)
                top.set_xticklabels([
                    f"{v:.0f}" if np.isfinite(v) and v >= 10
                    else (f"{v:.1f}" if np.isfinite(v) else "∞")
                    for v in arp
                ])
                top.set_xlabel(
                    "Average Return Period (ARP, years)",
                    fontsize=9,
                    labelpad=4,
                )
                top.tick_params(labelsize=8, length=3)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=int(cfg.get("plotting", {}).get("dpi", 300)), bbox_inches="tight")
    plt.close(fig)


def _comparison_cfg(cfg):
    return _map_cfg(cfg).get("comparison", {}) or {}


def _pairwise_models(cfg):
    """Return unique requested model pairs in stable order."""
    comp = _comparison_cfg(cfg)
    pairs = comp.get(
        "pairs",
        [
            ["Davies_FAUS", "Davies_VAUS"],
            ["Davies_FAUS", "Davies_HS"],
            ["Davies_VAUS", "Davies_HS"],
        ],
    )
    out = []
    for pair in pairs:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = str(pair[0]), str(pair[1])
            if a != b and (a, b) not in out:
                out.append((a, b))
    return out


def _pair_difference_dataframe(a: pd.DataFrame, b: pd.DataFrame, column: str) -> pd.DataFrame:
    """Inner-join common POIs and compute A - B without changing source metrics."""
    aa = a[["poi", "lat", "lon", column]].copy()
    bb = b[["poi", column]].copy()
    aa[column] = pd.to_numeric(aa[column], errors="coerce")
    bb[column] = pd.to_numeric(bb[column], errors="coerce")
    merged = aa.merge(bb, on="poi", how="inner", suffixes=("_a", "_b"))
    va = merged[f"{column}_a"].to_numpy(float)
    vb = merged[f"{column}_b"].to_numpy(float)
    merged["difference"] = va - vb
    merged["relative_percent"] = np.where(
        np.isfinite(vb) & (vb != 0),
        100.0 * (va - vb) / vb,
        np.nan,
    )
    return merged


def plot_pair_difference_map(
    data: pd.DataFrame,
    value_col: str,
    title: str,
    output: Path,
    cfg: dict,
    label: str,
    metric_kind: str,
):
    """Plot A-B differences with a symmetric diverging scale centered at zero."""
    if value_col not in data.columns:
        return

    values = pd.to_numeric(data[value_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(values)
    if not valid.any():
        return

    d = data.loc[valid].copy()
    vals = values[valid]

    if metric_kind == "poe_difference":
        cmap = "RdBu_r"
        limit_cfg = _comparison_cfg(cfg).get("poe_difference_vmax", None)
    elif metric_kind == "height_difference":
        cmap = "RdBu_r"
        limit_cfg = _comparison_cfg(cfg).get("height_difference_vmax_m", None)
    else:
        cmap = "RdBu_r"
        limit_cfg = _comparison_cfg(cfg).get("relative_difference_vmax_percent", None)

    observed = float(np.nanmax(np.abs(vals))) if len(vals) else 0.0
    vmax = float(limit_cfg) if limit_cfg is not None else observed
    if not np.isfinite(vmax) or vmax <= 0:
        return
    vmax = max(vmax, observed) if limit_cfg is None else vmax

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(11.7, 4.9))
    m = add_basemap(ax, cfg)
    add_pacific_label(ax, m)

    x = _lon0360(d["lon"].to_numpy(float))
    y = d["lat"].to_numpy(float)
    xx, yy = m(x, y) if m is not None else (x, y)

    sc = ax.scatter(
        xx, yy,
        c=np.clip(d[value_col].to_numpy(float), -vmax, vmax),
        s=float(_map_cfg(cfg).get("scatter_size", 24)),
        cmap=cmap,
        norm=norm,
        edgecolors="black",
        linewidths=0.12,
        zorder=5,
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    cbar = fig.colorbar(
        sc, ax=ax, orientation="horizontal",
        fraction=0.055, pad=0.12, aspect=45
    )
    cbar.set_label(label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=int(cfg.get("plotting", {}).get("dpi", 300)), bbox_inches="tight")
    plt.close(fig)


def run_pairwise_difference_maps(
    metric_tables: dict[str, pd.DataFrame],
    outdir: Path,
    family: str,
    gl: bool,
    thresholds: list[float],
    arps: list[float],
    poe_years: float,
    cfg: dict,
):
    """Generate absolute A-B difference maps, plus optional relative MIH % maps."""
    comp = _comparison_cfg(cfg)
    if not bool(comp.get("make_difference_maps", True)):
        return

    gl_label = "gl" if gl else "non_gl"
    base = outdir / "maps" / "comparison" / gl_label / family / "differences"

    pairs = _pairwise_models(cfg)

    for a_name, b_name in pairs:
        if a_name not in metric_tables or b_name not in metric_tables:
            continue

        a = metric_tables[a_name]
        b = metric_tables[b_name]
        pair_tag = f"{model_file_tag(a_name)}_minus_{model_file_tag(b_name)}"

        # Absolute PoE differences (percentage points).
        for threshold in thresholds:
            col = f"poe_{poe_years:g}yr_{threshold:g}m"
            if col not in a.columns or col not in b.columns:
                continue
            pair = _pair_difference_dataframe(a, b, col)
            plot_pair_difference_map(
                pair,
                "difference",
                f"{model_display(a_name)} − {model_display(b_name)} — ΔPoE — {family} — "
                f"{'GL' if gl else 'non-GL'} — MIH = {threshold:g} m — "
                f"{poe_years:g}-yr exposure",
                base / f"DeltaPoE_{poe_years:g}yr_{threshold:g}m_{pair_tag}.png",
                cfg,
                "Δ Probability of Exceedance (percentage points)",
                "poe_difference",
            )

        # Absolute MIH/height differences in metres.
        for arp in arps:
            for stat in ("mean", "median", "p16", "p84"):
                col = f"mih_{arp:g}yr_{stat}"
                if col not in a.columns or col not in b.columns:
                    continue

                pair = _pair_difference_dataframe(a, b, col)
                plot_pair_difference_map(
                    pair,
                    "difference",
                    f"{model_display(a_name)} − {model_display(b_name)} — Δ Tsunami Maximum Amplitude — "
                    f"{family} — {'GL' if gl else 'non-GL'} — "
                    f"ARP = {arp:g} yr — {stat}",
                    base / f"Delta_{arp:g}yr_{stat}_{pair_tag}.png",
                    cfg,
                    "Difference in Tsunami Maximum Amplitude (m)",
                    "height_difference",
                )

                # Optional relative percentage difference, matching the original
                # diagnostic workflow: 100*(A-B)/B.
                if bool(comp.get("make_relative_height_difference_maps", False)):
                    plot_pair_difference_map(
                        pair,
                        "relative_percent",
                        f"{model_display(a_name)} − {model_display(b_name)} — Relative Tsunami Maximum "
                        f"Amplitude difference — {family} — "
                        f"{'GL' if gl else 'non-GL'} — ARP = {arp:g} yr — {stat}",
                        base / f"Relative_percent_{arp:g}yr_{stat}_{pair_tag}.png",
                        cfg,
                        "Relative Tsunami Maximum Amplitude difference (%) = 100 × (A − B) / B",
                        "relative_height_percent",
                    )


def run_comparison_maps(
    metric_tables: dict[str, pd.DataFrame],
    outdir: Path,
    family: str,
    gl: bool,
    thresholds: list[float],
    arps: list[float],
    poe_years: float,
    cfg: dict,
):
    gl_label = "gl" if gl else "non_gl"
    base = outdir / "maps" / "comparison" / gl_label / family

    for threshold in thresholds:
        column = f"poe_{poe_years:g}yr_{threshold:g}m"
        plot_three_model_comparison(
            metric_tables,
            column,
            f"AU-PTHA VAUS FAUS HS — "
            f"{family} — {'GL' if gl else 'non-GL'} — "
            f"PoE in {poe_years:g} yr at Tsunami Maximum Amplitude = {threshold:g} m",
            base / f"{COMPARISON_FILE_TAG}_PoE_{poe_years:g}yr_{threshold:g}m.png",
            cfg,
            metric_type="poe",
        )

    for arp in arps:
        for stat in ("mean", "median", "p16", "p84"):
            column = f"mih_{arp:g}yr_{stat}"
            plot_three_model_comparison(
                metric_tables,
                column,
                f"AU-PTHA VAUS FAUS HS — "
                f"{family} — {'GL' if gl else 'non-GL'} — "
                f"Tsunami Maximum Amplitude at ARP={arp:g} yr — {stat}",
                base / f"{COMPARISON_FILE_TAG}_{arp:g}yr_{stat}.png",
                cfg,
                metric_type="height",
            )

    # Pairwise cross-model diagnostics: absolute differences, and optionally
    # relative differences in percent. This does not modify the three-panel maps.
    run_pairwise_difference_maps(
        metric_tables,
        outdir,
        family,
        gl,
        thresholds,
        arps,
        poe_years,
        cfg,
    )


# =============================================================================
# MAP WORKFLOW
# =============================================================================

def run_maps(
    models: dict[str, Path],
    outdir: Path,
    coordinates: pd.DataFrame,
    families: list[str],
    thresholds: list[float],
    arps: list[float],
    poe_years: float,
    cfg: dict,
):
    cfg = dict(cfg)
    cfg["poe_years"] = poe_years

    gl_cfg = yaml_get(cfg, "processing", "green_law", default={}) or {}
    gl_branches = []
    if gl_cfg.get("produce_non_gl", True):
        gl_branches.append(False)
    if gl_cfg.get("enabled", True) and gl_cfg.get("produce_gl", True):
        gl_branches.append(True)
    make_model_maps = bool(_map_cfg(cfg).get("make_model_maps", True))
    make_comparison_maps = bool(_map_cfg(cfg).get("make_comparison_maps", True))

    for family in families:
        for gl in gl_branches:

            metric_tables = {}

            for model in models:
                summed_dir = outdir / "summed_curves" / safe_name(model)

                metrics = calculate_metrics(
                    model,
                    summed_dir,
                    coordinates,
                    family,
                    gl,
                    thresholds,
                    arps,
                    poe_years,
                )

                metric_tables[model] = metrics
                print(
                    f"[MAP] {model} | {family} | "
                    f"{'GL' if gl else 'non-GL'}: {len(metrics)} POIs matched"
                )

                if make_model_maps and not metrics.empty:
                    run_single_model_maps(
                        model,
                        metrics,
                        outdir,
                        family,
                        gl,
                        thresholds,
                        arps,
                        cfg,
                    )

            # Only the requested three-model comparison.
            if not make_comparison_maps:
                continue
            run_comparison_maps(
                metric_tables,
                outdir,
                family,
                gl,
                thresholds,
                arps,
                poe_years,
                cfg,
            )


# =============================================================================
# TEMPLATE CSV
# =============================================================================

def write_template_csv(outdir: Path):
    path = outdir / "GTMplots_v13_expected_columns.csv"
    pd.DataFrame(columns=ALL_COLUMNS).to_csv(path, index=False)
    print(f"[OK] Expected-column CSV -> {path}")


# =============================================================================
# MAIN
# =============================================================================

def load_yaml_config(config_path: str | Path) -> dict:
    config_path = Path(config_path).expanduser().resolve()
    if not config_path.exists():
        raise SystemExit(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise SystemExit("The YAML configuration must contain a mapping.")

    return cfg


def yaml_get(cfg: dict, *keys, default=None):
    value = cfg
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def validate_yaml_config(cfg: dict):
    for section in ["models", "poi_coordinates", "output", "hazard"]:
        if section not in cfg:
            raise SystemExit(
                f"Missing required YAML setting/section: '{section}'"
            )

    if not cfg["models"]:
        raise SystemExit("YAML 'models' cannot be empty.")

    for model in ["Davies_FAUS", "Davies_VAUS", "Davies_HS"]:
        if model not in cfg["models"]:
            print(f"[WARNING] Comparison model missing: {model}")

    if not yaml_get(cfg, "hazard", "thresholds_m", default=[]):
        raise SystemExit("YAML hazard.thresholds_m cannot be empty.")

    if not yaml_get(cfg, "hazard", "arp_years", default=[]):
        raise SystemExit("YAML hazard.arp_years cannot be empty.")



def report_coordinate_count(coords, expected=None):
    """Print the number of POIs; warn if YAML processing.expected_pois differs."""
    n = len(coords)
    print(f"[POI] Read {n} POIs from coordinate CSV")
    if expected is not None and n != int(expected):
        print(f"[WARNING] Expected {expected} POIs, but coordinate file contains {n}.")
    return n


def main():
    parser = argparse.ArgumentParser(
        description="GTMplots_v13 tsunami hazard plotting workflow"
    )

    parser.add_argument(
        "--config",
        required=True,
        help="YAML configuration file.",
    )

    parser.add_argument(
        "--skip-summation", "--skip-sum",
        dest="skip_summation",
        action="store_true",
        help="Skip summation and use existing output/summed_curves.",
    )

    parser.add_argument(
        "--skip-curves",
        action="store_true",
        help="Skip hazard-curve plots.",
    )

    parser.add_argument(
        "--skip-maps",
        action="store_true",
        help="Skip all maps.",
    )

    parser.add_argument(
        "--rebuild-nc", action="store_true",
        help="Rebuild the NetCDF raw matrix from the CSV files.",
    )
    parser.add_argument(
        "--skip-nc-conversion", action="store_true",
        help="Do not build NetCDF matrices; require existing matrices.",
    )
    parser.add_argument(
        "--convert-nc-only", action="store_true",
        help="Build/rebuild NetCDF matrices and stop before summation/plots.",
    )
    parser.add_argument(
        "--nc-compression", type=int, default=4, choices=range(0, 10),
        help="NetCDF/HDF5 compression level (0-9; default 4).",
    )
    parser.add_argument(
        "--nc-chunk-records", type=int, default=64,
        help="Number of source records per NetCDF chunk (default 64).",
    )

    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    validate_yaml_config(cfg)

    outdir = Path(
        yaml_get(
            cfg, "output", "directory",
            default="GTMplots_v13_out",
        )
    ).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    models = {
        str(model): Path(path).expanduser().resolve()
        for model, path in cfg["models"].items()
    }

    poi_coords = Path(cfg["poi_coordinates"]).expanduser().resolve()

    poi_column = yaml_get(
        cfg, "input", "poi_column", default="POI"
    )
    lat_column = yaml_get(
        cfg, "input", "latitude_column", default="lat"
    )
    lon_column = yaml_get(
        cfg, "input", "longitude_column", default="lon"
    )

    if not poi_coords.exists():
        raise SystemExit(f"POI coordinate CSV not found: {poi_coords}")
    coords = load_coordinates(poi_coords, poi_column, lat_column, lon_column)
    allowed_pois = set(coords["poi"].astype(str).str.strip())
    report_coordinate_count(
        coords, yaml_get(cfg, "processing", "expected_pois", default=None)
    )

    families = yaml_get(
        cfg, "processing", "families",
        default=["rate", "variable_mu"],
    )

    exposure_years = float(
        yaml_get(
            cfg, "hazard", "exposure_period_years",
            default=50,
        )
    )

    thresholds = [
        float(v)
        for v in yaml_get(
            cfg, "hazard", "thresholds_m",
            default=[1, 3, 5, 10],
        )
    ]

    arps = [
        float(v)
        for v in yaml_get(
            cfg, "hazard", "arp_years",
            default=[100, 500, 1000],
        )
    ]

    dpi = int(
        yaml_get(
            cfg, "plotting", "dpi",
            default=300,
        )
    )

    green_law_cfg = yaml_get(
        cfg, "processing", "green_law",
        default={},
    )

    curve_cfg = yaml_get(
        cfg, "plotting", "curves",
        default={},
    )

    print("=" * 72)
    print("GTMplots_v13_NC")
    print("=" * 72)
    print(f"[CONFIG] {Path(args.config).resolve()}")
    print(f"[OUTPUT] {outdir}")
    print(f"[MODELS] {', '.join(models.keys())}")
    print(f"[FAMILIES] {', '.join(families)}")
    print(f"[EXPOSURE] {exposure_years:g} years")
    print(f"[THRESHOLDS] {thresholds}")
    print(f"[ARPs] {arps}")
    print()

    # 0. NETCDF MATRIX
    if args.convert_nc_only:
        nc_dir = outdir / "netcdf_matrix"
        nc_dir.mkdir(parents=True, exist_ok=True)
        for model, model_dir in models.items():
            nc_path = nc_dir / f"{safe_name(model)}_raw_matrix.nc"
            if args.rebuild_nc and nc_path.exists():
                nc_path.unlink()
            if not nc_path.exists():
                build_netcdf_matrix(
                    model, model_dir, nc_path, allowed_pois=allowed_pois,
                    compression=args.nc_compression,
                    chunk_records=args.nc_chunk_records,
                )
            else:
                print(f"[NC] Existing matrix: {nc_path}")
        print("\n[DONE] NetCDF matrix build completed.")
        print(f"[OUT] {nc_dir}")
        return

    # 1. SUM
    if not args.skip_summation:
        print("========== 1. SUMMATION ==========")
        run_netcdf_summation(
            models, outdir,
            allowed_pois=allowed_pois,
            rebuild_nc=args.rebuild_nc,
            skip_nc_conversion=args.skip_nc_conversion,
            compression=args.nc_compression,
            chunk_records=args.nc_chunk_records,
        )
    else:
        print("========== 1. SUMMATION: SKIPPED ==========")
        print(f"Using existing: {outdir / 'summed_curves'}")

    # 2. CURVES
    if not args.skip_curves:
        print("\n========== 2. CURVES ==========")
        run_curves(
            models,
            outdir,
            families,
            dpi=dpi,
            exposure_years=exposure_years,
            green_law_cfg=green_law_cfg,
            curve_cfg=curve_cfg,
            allowed_pois=allowed_pois,
        )

    # 3 + 4. MAPS
    if not args.skip_maps:
        if not poi_coords.exists():
            raise SystemExit(
                f"Maps require a valid POI coordinate file: {poi_coords}"
            )

        print("\n========== 3-4. MAPS + MODEL COMPARISONS ==========")

        run_maps(
            models,
            outdir,
            coords,
            families,
            thresholds,
            arps,
            exposure_years,
            cfg,  # full YAML: plotting.maps, map_extent, map_ticks, dpi
        )

    print("\n[DONE] GTMplots_v13 workflow completed.")
    print(f"[OUT] {outdir}")


if __name__ == "__main__":
    main()
