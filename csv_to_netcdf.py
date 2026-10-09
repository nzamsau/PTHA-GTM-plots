#!/usr/bin/env python3
"""
csv_to_netcdf.py

Pack the per-POI hazard-curve CSVs of ONE subduction zone (all_hc_<subduction>_<POI>.csv)
into TWO NetCDF files with dimensions (station, mih_thresholds):

    hazard_curves_<subduction>_nogl.nc : the columns without the _gl suffix
    hazard_curves_<subduction>_gl.nc   : the columns with the _gl suffix

    station = every POI of the POI file, always in the same order, so files of
              different subductions can be added element-wise
    mih_thresholds = tsunami maximum amplitude thresholds (identical in all CSVs of the subduction)
    one float32 variable (station, mih_thresholds) per column; names and number of
    columns are taken from the CSV header (every column except mih_thresholds)

DART stations (POI id starting with 'DART') have no Green's-law correction: in the
_gl file their *_gl variables hold the values of the matching non-_gl columns.

Storage is reduced by float32 + shuffle + zlib; --sig-digits N additionally rounds
the mantissa to N significant digits (0 = off, the default).

Example (one subduction):
    python3 csv_to_netcdf.py --subduction-dir /data/csv/seram \
        --poi-file POI_lon_lat_ID.txt --output-dir /data/netcdf

Example (every subfolder of /data/csv that contains all_hc_*.csv, one per subduction):
    python3 csv_to_netcdf.py --root-dir /data/csv \
        --poi-file POI_lon_lat_ID.txt --output-dir /data/netcdf
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

X_COLUMN = "mih_thresholds"
GL_SUFFIX = "_gl"
PREFIX = "all_hc_"


def read_poi_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, sep=r"[,\s]+", engine="python", usecols=[0, 1, 2],
                     names=["lon", "lat", "poi"], dtype={"poi": str})
    df["poi"] = df["poi"].str.strip()
    return df.drop_duplicates("poi").reset_index(drop=True)


def poi_from_filename(stem: str, index: dict[str, int]) -> str | None:
    """stem is the name without 'all_hc_'; the POI is the longest suffix starting after a '_' (or at 0)."""
    for i in range(len(stem)):
        if (i == 0 or stem[i - 1] == "_") and stem[i:] in index:
            return stem[i:]
    return None


def read_columns(path: Path) -> list[str]:
    """Hazard columns of a CSV: every column except mih_thresholds."""
    header = list(pd.read_csv(path, nrows=0).columns)
    if X_COLUMN not in header:
        raise SystemExit(f"{path.name}: no '{X_COLUMN}' column")
    return [c for c in header if c != X_COLUMN]


def read_curve(path: Path, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    wanted = {X_COLUMN, *columns}
    df = pd.read_csv(path, usecols=lambda c: c in wanted)
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")
    x = pd.to_numeric(df[X_COLUMN], errors="coerce").to_numpy(np.float64)
    vals = np.column_stack([pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64) for c in columns])
    return x, vals


def is_dart(poi: str) -> bool:
    return poi.upper().startswith("DART")


def source_column(var: str, dart: bool) -> str:
    """CSV column that feeds `var` for a station (DARTs never use the _gl columns)."""
    return var[: -len(GL_SUFFIX)] if dart and var.endswith(GL_SUFFIX) else var


def write_nc(path: Path, variables: dict[str, np.ndarray], pois: pd.DataFrame, mih: np.ndarray,
             args, attrs: dict) -> None:
    n_sta = len(pois)
    tmp = path.with_suffix(".nc.tmp")
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as ds:
        ds.createDimension("station", n_sta)
        ds.createDimension(X_COLUMN, len(mih))
        v = ds.createVariable("station", "i4", ("station",))
        v.long_name = "integer index of the POI in the POI file"
        v[:] = np.arange(n_sta, dtype=np.int32)
        v = ds.createVariable("poi", str, ("station",))
        v.long_name = "POI identifier"
        v[:] = np.array(pois["poi"], dtype=object)
        v = ds.createVariable("is_dart", "i1", ("station",))
        v.long_name = "1 for DART stations (no Green's-law correction)"
        v[:] = pois["poi"].map(is_dart).to_numpy(np.int8)
        for name, long_name, units in (("lon", "station_longitude", "degrees_east"),
                                       ("lat", "station_latitude", "degrees_north")):
            v = ds.createVariable(name, "f8", ("station",))
            v.long_name, v.units = long_name, units
            v[:] = pois[name].to_numpy(np.float64)
        v = ds.createVariable(X_COLUMN, "f8", (X_COLUMN,))
        v.long_name, v.units = "tsunami maximum amplitude thresholds", "m"
        v[:] = mih

        kw = dict(zlib=True, complevel=args.complevel, shuffle=True,
                  chunksizes=(min(n_sta, 512), len(mih)), fill_value=np.float32(np.nan))
        if args.sig_digits:
            kw.update(significant_digits=args.sig_digits, quantize_mode="GranularBitRound")
        for col, arr in variables.items():
            v = ds.createVariable(col, "f4", ("station", X_COLUMN), **kw)
            v.units = "events per year"
            v.long_name = f"exceedance rate, CSV column {col}"
            v[:] = arr
        for k, val in attrs.items():
            setattr(ds, k, val)
    tmp.replace(path)


def build(args) -> list[Path]:
    subduction_dir = Path(args.subduction_dir)
    subduction = args.subduction or subduction_dir.name
    pois = read_poi_file(Path(args.poi_file))
    if args.max_pois:
        pois = pois.iloc[: args.max_pois]
    index = {p: i for i, p in enumerate(pois["poi"])}
    n_sta = len(pois)

    files: dict[str, Path] = {}
    ignored = 0
    with os.scandir(subduction_dir) as it:
        for e in it:
            if not (e.name.startswith(PREFIX) and e.name.endswith(".csv")):
                continue
            poi = poi_from_filename(e.name[len(PREFIX):-4], index)
            if poi is None:
                ignored += 1
            else:
                files[poi] = Path(e.path)
    if not files:
        raise SystemExit(f"No {PREFIX}*.csv matching the POI list in {subduction_dir}")
    missing = [p for p in index if p not in files]
    print(f"[{subduction}] {len(files)}/{n_sta} POIs with a file, {len(missing)} missing, {ignored} files ignored (not in POI list)")

    mih = None
    data = None
    bad: list[str] = []
    csv_bytes = 0
    t0 = time.time()
    items = sorted(files.items(), key=lambda kv: index[kv[0]])

    value_columns = read_columns(items[0][1])
    unpaired = [c for c in value_columns if c.endswith(GL_SUFFIX) and c[: -len(GL_SUFFIX)] not in value_columns]
    if unpaired:
        raise SystemExit(f"GL columns without a non-GL counterpart (needed for DARTs): {unpaired}")
    n_gl = sum(c.endswith(GL_SUFFIX) for c in value_columns)
    print(f"[{subduction}] {len(value_columns)} columns from {items[0][1].name} ({len(value_columns) - n_gl} non-GL, {n_gl} GL)")

    def load(item):
        try:
            x, vals = read_curve(item[1], value_columns)
            return x, vals, item[1].stat().st_size, None
        except Exception as exc:
            return None, None, 0, exc

    with ThreadPoolExecutor(args.workers) as pool:
        results = pool.map(load, items)
        for k, ((poi, path), (x, vals, size, exc)) in enumerate(zip(items, results), 1):
            if exc is not None:
                print(f"[WARN] {path.name}: {exc}")
                bad.append(poi)
                continue
            if mih is None:
                mih = x
                data = np.full((len(value_columns), n_sta, len(mih)), np.nan, dtype=np.float32)
            if len(x) != len(mih) or not np.allclose(x, mih, rtol=1e-9, atol=0, equal_nan=True):
                print(f"[WARN] {path.name}: mih_thresholds differ from the first file, skipped")
                bad.append(poi)
                continue
            data[:, index[poi], :] = vals.T.astype(np.float32)
            csv_bytes += size
            if k % 2000 == 0:
                print(f"[{subduction}] {k}/{len(files)} files read ({time.time() - t0:.0f} s)")
    if data is None:
        raise SystemExit("No CSV could be read")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attrs = {
        "subduction_name": subduction,
        "source_csv_directory": str(subduction_dir),
        "poi_file": str(Path(args.poi_file).resolve()),
        "significant_digits": int(args.sig_digits),
        "pois_without_data": ", ".join(missing + bad),
        "history": f"{dt.datetime.now().isoformat(timespec='seconds')} created by csv_to_netcdf.py",
    }

    col_pos = {c: j for j, c in enumerate(value_columns)}
    dart_rows = np.array([is_dart(p) for p in pois["poi"]])
    nogl = {c: data[col_pos[c]] for c in value_columns if not c.endswith(GL_SUFFIX)}
    gl = {}
    for c in value_columns:
        if c.endswith(GL_SUFFIX):
            arr = data[col_pos[c]].copy()
            arr[dart_rows] = data[col_pos[source_column(c, True)]][dart_rows]
            gl[c] = arr

    outs = []
    for tag, variables, extra in (
        ("nogl", nogl, {"content": "columns without _gl"}),
        ("gl", gl, {"content": "*_gl columns; DART stations hold the non-_gl values"}),
    ):
        out = out_dir / f"hazard_curves_{subduction}_{tag}.nc"
        write_nc(out, variables, pois, mih, args, {**attrs, **extra})
        nc_bytes = out.stat().st_size
        print(f"[{subduction}] wrote {out}: {nc_bytes / 1e6:.1f} MB (sig_digits={args.sig_digits})")
        outs.append(out)
    print(f"[{subduction}] CSV input: {csv_bytes / 1e6:.1f} MB; {len(missing) + len(bad)} POIs without data")

    if args.verify:
        for out in outs:
            verify(out, files, index, value_columns, args.verify)
    return outs


def verify(nc_path: Path, files: dict[str, Path], index: dict[str, int], value_columns: list[str], n: int) -> None:
    """Compare random POIs read back from the NetCDF with the original CSVs."""
    rng = np.random.default_rng(0)
    pois = sorted(files)
    pick = rng.choice(pois, size=min(n, len(pois)), replace=False)
    worst = 0.0
    with netCDF4.Dataset(nc_path) as ds:
        names = [c for c in value_columns if c in ds.variables]
        for poi in pick:
            _, csv = read_curve(files[poi], value_columns)
            ref = np.stack([csv[:, value_columns.index(source_column(c, is_dart(poi)))] for c in names], axis=1)
            got = np.stack([ds[c][index[poi], :] for c in names], axis=1).astype(np.float64)
            ok = np.isfinite(ref) & (ref > 0)
            if np.any(np.isnan(got) != np.isnan(ref)):
                print(f"[VERIFY] NaN pattern differs for {poi}")
            worst = max(worst, float(np.max(np.abs(got[ok] - ref[ok]) / ref[ok])) if ok.any() else 0.0)
    print(f"[VERIFY] {nc_path.name}: {len(pick)} POIs, max relative error {worst:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--subduction-dir", help="folder with all_hc_<subduction>_<POI>.csv")
    src.add_argument("--root-dir", help="folder whose subfolders are subductions; all are converted")
    ap.add_argument("--poi-file", required=True, help="headerless: lon lat POI extra")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--subduction", help="subduction name for the output file (default: folder name)")
    ap.add_argument("--sig-digits", type=int, default=0,
                    help="significant decimal digits kept (GranularBitRound); 0 = plain float32 (default: 0)")
    ap.add_argument("--complevel", type=int, default=4, help="zlib level 1-9 (default: 4)")
    ap.add_argument("--verify", type=int, default=20, help="POIs re-read and compared with the CSV (0 = off)")
    ap.add_argument("--workers", type=int, default=16, help="parallel CSV readers (I/O bound; default: 16)")
    ap.add_argument("--max-pois", type=int, default=0, help="only the first N POIs of the POI file (testing)")
    args = ap.parse_args()

    if args.root_dir is None:
        build(args)
        return
    if args.subduction:
        ap.error("--subduction only applies to --subduction-dir")
    subs = [d for d in sorted(Path(args.root_dir).iterdir()) if d.is_dir() and has_curves(d)]
    if not subs:
        raise SystemExit(f"No subfolder of {args.root_dir} contains {PREFIX}*.csv files")
    print(f"Converting {len(subs)} subductions: {', '.join(d.name for d in subs)}")
    for d in subs:
        args.subduction_dir = str(d)
        build(args)


def has_curves(folder: Path) -> bool:
    with os.scandir(folder) as it:
        return any(e.name.startswith(PREFIX) and e.name.endswith(".csv") for e in it)


if __name__ == "__main__":
    main()
