#!/usr/bin/env python3
"""
GTMplots_v13.py -VRESION 1.3.0 29-09-2026
===============

Simplified tsunami hazard-curve summation, curve plotting and map plotting.

Workflow
--------
1) SUM
   - Read the hazard_curves_<subduction>_{nogl,gl}.nc files of each model
     (made by csv_to_netcdf.py) from the model directory.
   - Sum the 24 rate/statistic columns independently over the subductions.
   - Keep mih_thresholds unchanged.
   - Write ONE summed NetCDF per model (summed_curves/<model>_summed_hazard_curves.nc).
     Percentiles combined assuming comonotonic source zones

   - Also write GL MIH at the 15 reference PoE targets as XML, one file per model,
     family and statistic (mean, median, p16, p84, CI25, CI975):
     <output.directory>/GTHM26-<family>-<stat>.xml (tsunamiName="GTHM26";
     family "rate" is named constant_mu in the file names; with several
     models the file name is prefixed by "<model>_").

2) CURVES
   - Plot non-GL and GL separately.
   - Supports the "rate" family and the "variable_mu" family.
   - Main curve = mean; optional median and 16/84 percentiles.
   - NOTE: ~1 s per figure, so all ~21.8K POIs x 2 families x GL/non-GL takes
     about a day. Use --skip-curves, or restrict the POI file, unless needed.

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

    python3 GTMplots_v13.py --config config_v13.yaml                 # all stages
    python3 GTMplots_v13.py --config config_v13.yaml \
        --skip-curves --skip-maps                                     # summation only
    python3 GTMplots_v13.py --config config_v13.yaml \
        --skip-summation                                              # reuse sums (no XML rewrite)

XML is written only together with summation (or with --write-xml). Plot
products go to <output.directory>/<folder>/ with file names prefixed by <name>_
when output.prefix is "folder/name" in the YAML.

Colormap (plotting.maps.height_colormap) and map tick spacing
(plotting.map_ticks) are set in YAML. imola and roma are supported
explicitly; other Crameri names (e.g. batlow) work if cmcrameri is installed.

POI coordinate CSV
------------------
Headerless, positional columns (comma-, tab- or space-separated):
    col 0 = longitude, col 1 = latitude, col 2 = POI id, col 3 = depth (optional)
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, NullFormatter
from matplotlib.colors import TwoSlopeNorm

try:
    import netCDF4
except ImportError as exc:
    raise SystemExit(
        "netCDF4 is required. Install it with: pip install netCDF4"
    ) from exc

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
NEAM_TABLE_EXPOSURE_YEARS = 50.0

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


def split_plot_prefix(value) -> tuple[Path, str]:
    """Split YAML output.prefix ("folder/name" or "name") into (subfolder, file prefix).

    The folder is created under output.directory and holds the plot products
    (maps, curves, diagnostics); the name is prepended to every plot file name.
    """
    text = str(value or "").strip().replace("\\", "/")
    if not text:
        return Path(), ""
    if text.startswith("/") or ".." in text.split("/"):
        raise SystemExit(
            f"output.prefix must be a relative 'folder/name' without '..': {value!r}"
        )
    parts = [safe_name(p) for p in text.split("/") if p and p != "."]
    parts = [p for p in parts if p]
    if text.endswith("/"):
        return Path(*parts), ""
    return Path(*parts[:-1]), parts[-1] if parts else ""


def _prefixed_output(output: Path, cfg: dict) -> Path:
    """Prepend the configured file prefix (set by run_maps) to a plot file name."""
    prefix = cfg.get("_file_prefix", "")
    return output.with_name(f"{prefix}_{output.name}") if prefix else output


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


def numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


# =============================================================================
# 1. SUMMATION
# -----------------------------------------------------------------------------
# DEPENDENCE BETWEEN SOURCE ZONES (WHAT IS ASSUMED HERE)
# A POI receives tsunamis from all source zones; its total exceedance rate is
# the sum of the zones' rates. The MEAN total is exact for any dependence.
# For PERCENTILES (p16, median, p84) and CI bounds, summing the columns, as done
# below, assumes the zones are COMONOTONIC: all zones are at the same end of
# their epistemic range at the same time ("one shared coin").
# This holds when uncertainty comes from choices shared by all zones
# (e.g. one Mmax rule or scaling relation applied everywhere).
# It does NOT hold when uncertainty is zone-specific, e.g. segmented vs
# unsegmented judged separately for each zone ("one coin per zone"). Then the
# zones are independent or partly dependent, and the true p16-p84 band of the
# total is NARROWER than the summed one; the summed band is a conservative
# (widest) case.
# Adding segmented and unsegmented branches to the logic tree changes each
# zone's own range, but does not by itself make this summation
# non-comonotonic.
# To compute the non-comonotonic case, use per-branch rates per zone: sample
# shared choices once for all zones and zone-specific choices separately for
# each zone, sum the rates per sample, then take percentiles of the totals.
# Percentile columns alone cannot do this.
# This part will need revision, if we assume "different" coins are thrown, means:
# E.g. Chile and Kermadec each send 1 or 3 tsunamis (>1 m) to the POI per 10,000 yr, 50/50.
# Linked (one coin): total is 2 or 6. Separate coins: 2, 4 or 6, mostly 4. Same mean (4), narrower range.
# -----------------------------------------------------------------------------
# =============================================================================

NC_PREFIX = "hazard_curves_"
VALUE_COLUMNS = ALL_COLUMNS[1:]
_NOGL_COLUMNS = [c for c in VALUE_COLUMNS if not c.endswith(GL_SUFFIX)]
_GL_COLUMNS = [c for c in VALUE_COLUMNS if c.endswith(GL_SUFFIX)]


def find_subduction_files(
    model_dir: Path, use_nogl: bool = True, use_gl: bool = True,
) -> list[tuple[str, Path | None, Path | None]]:
    """Find files for the enabled branches, keyed by their subduction zone."""
    if not (use_nogl or use_gl):
        raise ValueError("At least one hazard branch must be enabled")

    suffixes = []
    if use_nogl:
        suffixes.append("_nogl.nc")
    if use_gl:
        suffixes.append("_gl.nc")

    files_by_branch = []
    for suffix in suffixes:
        files_by_branch.append({
            path.name[len(NC_PREFIX):-len(suffix)]: path
            for path in sorted(model_dir.glob(f"{NC_PREFIX}*{suffix}"))
        })

    if not any(files_by_branch):
        searched = ", ".join(f"{NC_PREFIX}*{suffix}" for suffix in suffixes)
        raise FileNotFoundError(f"No enabled-branch hazard files matching {searched} found in {model_dir}")
    if len(files_by_branch) == 2 and files_by_branch[0].keys() != files_by_branch[1].keys():
        nogl_only = sorted(files_by_branch[0].keys() - files_by_branch[1].keys())
        gl_only = sorted(files_by_branch[1].keys() - files_by_branch[0].keys())
        raise FileNotFoundError(
            f"Non-GL and GL subduction files differ in {model_dir}; "
            f"missing GL for {nogl_only}, missing non-GL for {gl_only}"
        )

    names = sorted(files_by_branch[0])
    return [
        (
            name,
            files_by_branch[0].get(name) if use_nogl else None,
            files_by_branch[-1].get(name) if use_gl else None,
        )
        for name in names
    ]


def summed_path(output_dir: Path, model: str) -> Path:
    return output_dir / "summed_curves" / f"{safe_name(model)}_summed_hazard_curves.nc"


def sum_model(model: str, model_dir: Path, output_dir: Path, allowed_pois=None,
              use_nogl: bool = True, use_gl: bool = True,
              families: list[str] | None = None) -> Path:
    """Sum all subduction files into ONE hazard curve per POI (one NetCDF per model).

    use_nogl / use_gl select which branch's files are read and written.
    """
    families = ["rate", "variable_mu"] if families is None else families
    if not families:
        raise ValueError("Select at least one family for summation")
    nogl_columns = [column for family in families for column in family_columns(family, False).values()]
    gl_columns = [column for family in families for column in family_columns(family, True).values()]
    subs = find_subduction_files(model_dir, use_nogl=use_nogl, use_gl=use_gl)
    print(f"[SUM] {model}: {len(subs)} subductions: {', '.join(s[0] for s in subs)}")
    print(f"[SUM] {model}: branches: {'non-GL ' if use_nogl else ''}{'GL' if use_gl else ''}")

    pois = mih = keep = None
    totals: dict[str, np.ndarray] = {}
    n_used = None

    for name, nogl, gl in subs:
        counted = False
        for path, columns in ((nogl, nogl_columns), (gl, gl_columns)):
            if path is None:
                continue
            with netCDF4.Dataset(path) as ds:
                ds.set_auto_mask(False)
                file_pois = [str(p) for p in ds["poi"][:]]
                file_mih = ds[X_COLUMN][:].astype(float)
                if pois is None:
                    pois, mih = file_pois, file_mih
                    keep = np.array([allowed_pois is None or p in allowed_pois for p in pois])
                    if not keep.any():
                        raise RuntimeError(f"No station in {path.name} matches the selected POIs")
                    n_used = np.zeros(int(keep.sum()), dtype=np.int16)
                elif file_pois != pois:
                    raise SystemExit(f"{path.name}: station list differs from the first file")
                elif len(file_mih) != len(mih) or not np.allclose(file_mih, mih, rtol=1e-9, atol=0):
                    raise SystemExit(f"{path.name}: MIH thresholds differ from the first file")
                for col in columns:
                    # NaN (POI without data in this subduction) contributes 0 to the sum.
                    arr = np.nan_to_num(ds[col][:][keep].astype(np.float64), nan=0.0)
                    totals[col] = totals.get(col, 0.0) + arr
                if not counted:
                    has_data = np.isfinite(ds[columns[0]][:][keep]).any(axis=1)
                    n_used += has_data.astype(np.int16)
                    counted = True
        print(f"[SUM] {model} | {name} added")

    kept_pois = [p for p, k in zip(pois, keep) if k]
    with_data = n_used > 0
    if not with_data.any():
        raise RuntimeError(f"{model}: no selected POI has data in any subduction")
    print(f"[SUM] {model}: {int(with_data.sum())}/{len(kept_pois)} POIs with data in at least one subduction")

    path = summed_path(output_dir, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".nc.tmp")
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as ds:
        ds.createDimension("station", int(with_data.sum()))
        ds.createDimension(X_COLUMN, len(mih))
        v = ds.createVariable("poi", str, ("station",))
        v[:] = np.array([p for p, w in zip(kept_pois, with_data) if w], dtype=object)
        v = ds.createVariable("n_subductions_used", "i2", ("station",))
        v[:] = n_used[with_data]
        v = ds.createVariable(X_COLUMN, "f8", (X_COLUMN,))
        v.units = "m"
        v[:] = mih
        for col in totals:
            v = ds.createVariable(col, "f4", ("station", X_COLUMN), zlib=True, complevel=4, shuffle=True,
                                  chunksizes=(min(int(with_data.sum()), 512), len(mih)))
            v.units = "events per year"
            v[:] = totals[col][with_data]
        ds.model = model
        ds.source_directory = str(model_dir)
        ds.subductions = ", ".join(s[0] for s in subs)
    tmp.replace(path)
    print(f"[SUM] {model} -> {path}")
    return path


def run_summation(models: dict[str, Path], outdir: Path, allowed_pois=None,
                  use_nogl: bool = True, use_gl: bool = True,
                  families: list[str] | None = None) -> None:
    for model, model_dir in models.items():
        sum_model(model, model_dir, outdir, allowed_pois=allowed_pois,
                  use_nogl=use_nogl, use_gl=use_gl, families=families)


@dataclass
class SummedCurves:
    poi: list[str]
    x: np.ndarray
    data: dict[str, np.ndarray]


def load_summed(output_dir: Path, model: str) -> SummedCurves:
    path = summed_path(output_dir, model)
    if not path.exists():
        raise SystemExit(f"Summed curves not found: {path}. Run the summation first (no --skip-summation).")
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        return SummedCurves(
            poi=[str(p) for p in ds["poi"][:]],
            x=ds[X_COLUMN][:].astype(float),
            data={c: ds[c][:] for c in VALUE_COLUMNS if c in ds.variables},
        )


def require_branch(summed: SummedCurves, gl: bool, model: str,
                   families: list[str] | None = None) -> None:
    families = ["rate", "variable_mu"] if families is None else families
    cols = [column for family in families for column in family_columns(family, gl).values()]
    if any(c not in summed.data for c in cols):
        raise SystemExit(
            f"{model}: the summed file is missing required {'GL' if gl else 'non-GL'} "
            f"columns for {', '.join(families)}. Check processing.families and "
            f"processing.green_law and rerun the summation."
        )


def iter_summed_curves(summed: SummedCurves, allowed_pois=None):
    """Yield (poi, DataFrame with mih_thresholds and the 24 summed columns)."""
    for i, poi in enumerate(summed.poi):
        if allowed_pois is not None and poi not in allowed_pois:
            continue
        yield poi, pd.DataFrame({X_COLUMN: summed.x, **{c: a[i] for c, a in summed.data.items()}})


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


def plot_curve(
    poi: str, df: pd.DataFrame, output_dir: Path, model: str, family: str, gl: bool,
    dpi: int = 300, exposure_years: float = 50.0, curve_cfg: dict | None = None,
    diagnostic_rows: list | None = None, file_prefix: str = "",
) -> None:
    """Plot all six statistics for one family and GL/non-GL branch."""
    cols=family_columns(family,gl)
    if X_COLUMN not in df.columns:
        return
    x=numeric_series(df,X_COLUMN).to_numpy(float)
    valid_x=np.isfinite(x)&(x>0)
    if valid_x.sum()<2:
        return
    order=np.argsort(x[valid_x]); xp=x[valid_x][order]

    curves={k:(numeric_series(df,c).to_numpy(float) if c in df.columns else None) for k,c in cols.items()}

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
    out=output_dir/f"{file_prefix + '_' if file_prefix else ''}{safe_name(poi)}_{family}_{'gl' if gl else 'non_gl'}.png"
    fig.tight_layout(); fig.savefig(out,dpi=dpi,bbox_inches="tight"); plt.close(fig)

def run_curves(models: dict[str, Path], outdir: Path, families: list[str], dpi: int = 300,
               exposure_years: float = 50.0, green_law_cfg: dict | None = None,
               curve_cfg: dict | None = None, allowed_pois=None,
               plot_dir: Path | None = None, file_prefix: str = "") -> None:
    green_law_cfg=green_law_cfg or {}; enabled=green_law_cfg.get("enabled",True)
    make_non_gl=green_law_cfg.get("produce_non_gl",True); make_gl=green_law_cfg.get("produce_gl",True)
    plot_dir=plot_dir or outdir
    diag=[]
    for model in models:
        summed=load_summed(outdir,model)
        n_sel=sum(1 for p in summed.poi if allowed_pois is None or p in allowed_pois)
        print(f"[CURVES] {model}: plotting {n_sel} selected summed POI curves")
        for family in families:
            for gl in ([False,True] if enabled and make_non_gl and make_gl else ([False] if make_non_gl else ([True] if enabled and make_gl else []))):
                target=plot_dir/"curves"/("gl" if gl else "non_gl")/family/safe_name(model)
                require_branch(summed,gl,model,families=[family])
                for poi,df in iter_summed_curves(summed,allowed_pois):
                    plot_curve(poi,df,target,model,family,gl,dpi=dpi,exposure_years=exposure_years,curve_cfg=curve_cfg,diagnostic_rows=diag,file_prefix=file_prefix)
    ddir=plot_dir/"diagnostics"; ddir.mkdir(parents=True,exist_ok=True)
    diag_file=ddir/f"{file_prefix + '_' if file_prefix else ''}curve_diagnostics.csv"
    pd.DataFrame(diag).to_csv(diag_file,index=False)
    print(f"[DIAGNOSTIC] {diag_file} ({len(diag)} rows)")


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


def _height_at_rate(x, rate, target_rate):
    """
    Invert an annual exceedance-rate hazard curve using log-log interpolation.

    IMPORTANT:
    - x = tsunami maximum amplitude / MIH thresholds (m)
    - rate = annual exceedance rate (1/year)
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

    if len(h) < 2 or not np.isfinite(target_rate) or target_rate <= 0:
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


def height_at_arp(x, rate, arp):
    """Invert an annual exceedance-rate curve to obtain height at an ARP."""
    if not np.isfinite(arp) or arp <= 0:
        return np.nan
    return _height_at_rate(x, rate, 1.0 / float(arp))


def height_at_poe(x, rate, poe, exposure_years):
    """Invert an annual exceedance-rate curve to obtain height at a PoE."""
    if (not np.isfinite(poe) or not 0 < poe < 1
            or not np.isfinite(exposure_years) or exposure_years <= 0):
        return np.nan
    target_rate = -np.log1p(-float(poe)) / float(exposure_years)
    return _height_at_rate(x, rate, target_rate)


def poe_column_prefix(poe):
    """Return the NEAM-style column prefix for a scientific-notation PoE."""
    mantissa, exponent = f"{float(poe):.0e}".split("e")
    return f"P{mantissa}E_{abs(int(exponent)):02d}"


def load_coordinates(path, poi_column="POI", lat_column="lat", lon_column="lon"):
    """
    Read the user's headerless 4-column POI coordinate CSV.

    Column 0 = longitude, column 1 = latitude, column 2 = POI identifier/name,
    column 3 (if present) = depth; NaN when absent.

    POI names are treated as opaque identifiers: ID*, Id*, comp*, DART*,
    station/country names, etc. are all handled without special rules.
    """
    import pandas as pd
    from io import StringIO
    # Comma, tab or any whitespace separator; strip lines so leading blanks don't create an empty column.
    with open(path, encoding="utf-8-sig") as fh:
        text = "\n".join(line.strip() for line in fh if line.strip())
    df = pd.read_csv(StringIO(text), header=None, sep=r"[,\s]+", engine="python")
    if df.shape[1] < 3:
        raise ValueError(
            f"Coordinate CSV must contain at least 3 columns (lon, lat, POI). "
            f"Found {df.shape[1]} columns."
        )
    coords = pd.DataFrame({
        "lon": pd.to_numeric(df.iloc[:, 0], errors="coerce"),
        "lat": pd.to_numeric(df.iloc[:, 1], errors="coerce"),
        "POI": df.iloc[:, 2].astype(str).str.strip(),
        "depth": (pd.to_numeric(df.iloc[:, 3], errors="coerce")
                  if df.shape[1] > 3 else np.nan),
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
    summed: SummedCurves,
    coordinates: pd.DataFrame,
    family: str,
    gl: bool,
    thresholds: list[float],
    arps: list[float],
    poe_years: float,
) -> pd.DataFrame:

    cols = family_columns(family, gl)
    rows = []

    for poi, df in iter_summed_curves(summed, set(coordinates["poi"])):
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


NEAM_TABLE_STATISTICS = (
    ("mean", "avg"),
    ("lower_ci", "P02.5"),
    ("p16", "P16"),
    ("median", "P50"),
    ("p84", "P84"),
    ("upper_ci", "P97.5"),
)


def calculate_neam_table(summed, coordinates, family, poe_probabilities, exposure_years):
    """Build NEAM-style MIH-at-PoE columns from one model's summed GL curves."""
    cols = family_columns(family, gl=True)
    coordinates = coordinates.drop_duplicates("poi", keep="first")
    selected_pois = set(coordinates["poi"])
    values_by_poi = {}

    for poi, df in iter_summed_curves(summed, selected_pois):
        x = numeric_series(df, X_COLUMN).to_numpy(float)
        row = {}
        for statistic, label in NEAM_TABLE_STATISTICS:
            curve_column = cols[statistic]
            if curve_column not in df.columns:
                continue
            rates = numeric_series(df, curve_column).to_numpy(float)
            for poe in poe_probabilities:
                column = f"{poe_column_prefix(poe)}{label}"
                row[column] = height_at_poe(x, rates, poe, exposure_years)
        values_by_poi[poi] = row

    rows = []
    for _, coordinate in coordinates.iterrows():
        poi = coordinate["poi"]
        rows.append({
            "POI": poi,
            "Region": "TBD",
            "Lon": coordinate["lon"],
            "Lat": coordinate["lat"],
            "Depth": coordinate["depth"] if "depth" in coordinate.index else np.nan,
            "hc_link": f"https://hazardcurves.tsunamidata.org/{poi}",
            **values_by_poi.get(poi, {}),
        })

    table_columns = ["POI", "Region", "Lon", "Lat", "Depth", "hc_link"]
    table_columns.extend(
        f"{poe_column_prefix(poe)}{label}"
        for statistic, label in NEAM_TABLE_STATISTICS
        for poe in poe_probabilities
    )
    return pd.DataFrame(rows, columns=table_columns)


def write_neam_tables(models, outdir, coordinates, families, poe_probabilities):
    """Write one GL NEAM-style CSV for each configured model and family."""
    table_dir = outdir / "epos_format_output"
    table_dir.mkdir(parents=True, exist_ok=True)

    for model in models:
        summed = load_summed(outdir, model)
        require_branch(summed, gl=True, model=model, families=families)
        for family in families:
            table = calculate_neam_table(
                summed, coordinates, family, poe_probabilities,
                NEAM_TABLE_EXPOSURE_YEARS,
            )
            path = table_dir / f"{safe_name(model)}_{safe_name(family)}_gl_epos_format.csv"
            table.to_csv(path, index=False, na_rep="NaN")
            print(f"[TABLE] {model} | {family} | GL -> {path}")


# One XML hazard-curve file per statistic: (curve key, file tag, hazardCurveField attributes).
XML_TSUNAMI_NAME = "GTHM26"
XML_FILE_PREFIX = "GTHM26"
XML_FAMILY_LABELS = {"rate": "constant_mu"}
XML_HAZARD_MODELS = {"rate": "Davies_HS_constant_mu", "variable_mu": "Davies_HS_variable_mu"}
XML_POE_LEVELS = (
    "1.0 0.5 0.2 0.1 0.05 0.02 0.01 0.005 0.002 0.001 "
    "0.0005 0.0002 0.0001 0.00005 0.00002"
)
XML_POE_PROBABILITIES = tuple(float(value) for value in XML_POE_LEVELS.split())
XML_STATISTICS = (
    ("mean", "mean", {"statistics": "mean"}),
    ("median", "median", {"percentileValue": "50", "statistics": "percentile"}),
    ("p16", "p16", {"percentileValue": "16", "statistics": "percentile"}),
    ("p84", "p84", {"percentileValue": "84", "statistics": "percentile"}),
    ("lower_ci", "CI25", {"percentileValue": "CI25", "statistics": "percentile"}),
    ("upper_ci", "CI975", {"percentileValue": "CI975", "statistics": "percentile"}),
)


def write_hazard_xml(path: Path, attrs: dict, mih, sites, exposure_years: float, stamp: str,
                     hazard_model: str):
    """Write reference-style MIH at fixed PoEs; sites are (code, lat, lon)."""
    field_attrs = "".join(f' {k}="{escape(v)}"' for k, v in attrs.items())
    tmp = path.with_suffix(".xml.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0" encoding="utf-8"?>\n<hazardResult>\n')
        fh.write(f'  <file_version date="{stamp}"/>\n')
        fh.write(f'  <hazardModel Model="ALL">{escape(hazard_model)}</hazardModel>\n')
        fh.write(f'  <timeterm deltaT="{exposure_years:g}yr"/>\n')
        fh.write(f'  <tsunami tsunamiName="{escape(XML_TSUNAMI_NAME)}"/>\n')
        fh.write(f"  <hazardCurveField{field_attrs}>\n")
        fh.write(f'    <IML IMT="POE">{XML_POE_LEVELS}</IML>\n')
        for (code, lat, lon), values in zip(sites, mih):
            heights = " ".join(repr(float(v)) if np.isfinite(v) else "None" for v in values)
            fh.write(
                "    <HCNode>\n      <site>\n"
                f"        <code>{escape(str(code))}</code>\n        <gmlPoint>\n"
                f"          <gmlpos>{lat!r} {lon!r}</gmlpos>\n"
                "        </gmlPoint>\n      </site>\n      <hazardCurve>\n"
                f"        <MIH>{heights}</MIH>\n"
                "      </hazardCurve>\n    </HCNode>\n"
            )
        fh.write("  </hazardCurveField>\n</hazardResult>\n")
    tmp.replace(path)


def write_xml_outputs(models, outdir, coordinates, families, exposure_years):
    """Write GL MIH at reference PoEs: one XML per model, family and statistic."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    coordinates = coordinates.drop_duplicates("poi", keep="first")

    for model in models:
        summed = load_summed(outdir, model)
        require_branch(summed, gl=True, model=model, families=families)
        index = {poi: i for i, poi in enumerate(summed.poi)}
        selected = coordinates[coordinates["poi"].isin(index)]
        if selected.empty:
            raise SystemExit(f"{model}: no coordinate POI found in the summed curves.")
        rows = [index[poi] for poi in selected["poi"]]
        sites = [
            (poi, float(lat), float(lon))
            for poi, lat, lon in zip(selected["poi"], selected["lat"], selected["lon"])
        ]
        # XML files go directly in the output directory; with several models the
        # model name is prepended so files are not overwritten.
        model_tag = f"{safe_name(model)}_" if len(models) > 1 else ""

        for family in families:
            cols = family_columns(family, gl=True)
            for statistic, tag, attrs in XML_STATISTICS:
                rates = np.asarray(summed.data[cols[statistic]], dtype=float)[rows]
                mih = [
                    [height_at_poe(summed.x, rate, poe, exposure_years)
                     for poe in XML_POE_PROBABILITIES]
                    for rate in rates
                ]
                label = XML_FAMILY_LABELS.get(family, family)
                path = outdir / f"{model_tag}{XML_FILE_PREFIX}-{safe_name(label)}-{tag}.xml"
                write_hazard_xml(path, attrs, mih, sites, exposure_years, stamp,
                                 XML_HAZARD_MODELS.get(family, family))
                print(f"[XML] {model} | {family} | GL | {tag} ({len(sites)} POIs) -> {path}")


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

    output = _prefixed_output(output, cfg)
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

    output = _prefixed_output(output, cfg)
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

    output = _prefixed_output(output, cfg)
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
    plot_dir: Path | None = None,
    file_prefix: str = "",
):
    plot_dir = plot_dir or outdir
    cfg = dict(cfg)
    cfg["poe_years"] = poe_years
    cfg["_file_prefix"] = file_prefix

    gl_cfg = yaml_get(cfg, "processing", "green_law", default={}) or {}
    gl_branches = []
    if gl_cfg.get("produce_non_gl", True):
        gl_branches.append(False)
    if gl_cfg.get("enabled", True) and gl_cfg.get("produce_gl", True):
        gl_branches.append(True)
    make_model_maps = bool(_map_cfg(cfg).get("make_model_maps", True))
    make_comparison_maps = bool(_map_cfg(cfg).get("make_comparison_maps", True))

    summed_by_model = {model: load_summed(outdir, model) for model in models}

    for family in families:
        for gl in gl_branches:

            metric_tables = {}

            for model in models:
                summed = summed_by_model[model]
                require_branch(summed, gl, model, families=[family])

                metrics = calculate_metrics(
                    model,
                    summed,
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
                        plot_dir,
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
                plot_dir,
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
        "--write-csv",
        action="store_true",
        help="Also write the NEAM-style MIH-at-PoE CSV tables (slow, off by default).",
    )

    parser.add_argument(
        "--write-xml",
        action="store_true",
        help="Also write the XML exports when summation is skipped "
             "(XML is otherwise written only together with summation).",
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

    # Plot products (maps, curves, diagnostics) go to <outdir>/<folder>/ and
    # get the file-name prefix; summed_curves/ and the XML files stay in outdir.
    plot_subdir, file_prefix = split_plot_prefix(
        yaml_get(cfg, "output", "prefix", default="")
    )
    plot_dir = outdir / plot_subdir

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

    poe_probabilities = [
        float(v)
        for v in yaml_get(
            cfg, "hazard", "poe_probabilities_50yr",
            default=[5e-1, 2e-1, 1e-1, 5e-2, 2e-2, 1e-2,
                     5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5],
        )
    ]
    if (not poe_probabilities
            or any(not 0 < poe < 1 for poe in poe_probabilities)
            or len({poe_column_prefix(poe) for poe in poe_probabilities}) != len(poe_probabilities)):
        raise SystemExit("hazard.poe_probabilities_50yr must contain unique probabilities between 0 and 1.")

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
    print("GTMplots_v13")
    print("=" * 72)
    print(f"[CONFIG] {Path(args.config).resolve()}")
    print(f"[OUTPUT] {outdir}")
    print(f"[PLOT PREFIX] folder={plot_subdir or '.'} name={file_prefix or '-'}")
    print(f"[MODELS] {', '.join(models.keys())}")
    print(f"[FAMILIES] {', '.join(families)}")
    print(f"[EXPOSURE] {exposure_years:g} years")
    print(f"[THRESHOLDS] {thresholds}")
    print(f"[TABLE PoE, {NEAM_TABLE_EXPOSURE_YEARS:g} yr] {poe_probabilities}")
    print(f"[ARPs] {arps}")
    print()

    # 1. SUM
    if not args.skip_summation:
        print("========== 1. SUMMATION ==========")
        use_gl = bool(green_law_cfg.get("enabled", True) and green_law_cfg.get("produce_gl", True))
        use_nogl = bool(green_law_cfg.get("produce_non_gl", True))
        if not (use_gl or use_nogl):
            raise SystemExit("processing.green_law: both GL and non-GL are disabled.")
        run_summation(models, outdir, allowed_pois=allowed_pois,
                  use_nogl=use_nogl, use_gl=use_gl, families=families)
    else:
        print("========== 1. SUMMATION: SKIPPED ==========")
        print(f"Using existing: {outdir / 'summed_curves'}")

    if args.write_csv:
        print("========== NEAM TABLES ==========")
        write_neam_tables(models, outdir, coords, families, poe_probabilities)

    if not args.skip_summation or args.write_xml:
        print("========== XML HAZARD CURVES ==========")
        write_xml_outputs(models, outdir, coords, families, exposure_years)
    else:
        print("========== XML HAZARD CURVES: SKIPPED (summation skipped; use --write-xml) ==========")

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
            plot_dir=plot_dir,
            file_prefix=file_prefix,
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
            plot_dir=plot_dir,
            file_prefix=file_prefix,
        )

    print("\n[DONE] GTMplots_v13 workflow completed.")
    print(f"[OUT] {outdir}")
    if plot_dir != outdir or file_prefix:
        print(f"[PLOTS] {plot_dir} (file prefix: {file_prefix or '-'})")


if __name__ == "__main__":
    main()
