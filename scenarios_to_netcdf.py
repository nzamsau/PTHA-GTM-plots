#!/usr/bin/env python3
"""
scenarios_to_netcdf.py

Pack the per-POI scenario CSVs of ONE subduction zone (scenarios_hmax_<subduction>_<POI>.csv)
into ONE NetCDF file  scenarios_hmax_<subduction>.nc  with dimensions (station, scenario).

Each CSV has one row per scenario and these columns (taken from the header):
    scenario_id                       -> variable (scenario,)   string, same in every CSV
    h_max_list, h_max_list_gl         -> variables (station, scenario)  float32, differ per POI
    rate_annual, rate_annual_*, ...   -> variables (scenario,)  float64, same in every CSV
                                         (stored once; checked on a random sample of CSVs)

Columns starting with --station-prefix (default 'h_max') are per-station; all the others are
per-scenario. station = every POI of the POI file, always in the same order, so files of
different subductions can be compared element-wise; POIs without a CSV hold NaN.
DART stations are flagged by is_dart; the data of their CSV are stored unchanged.

Storage is reduced by float32 + shuffle + zlib; --sig-digits N additionally rounds
the mantissa to N significant digits (0 = off, the default). CSVs are written to the NetCDF
station by station, so memory stays small.

Example (one subduction):
    python3 scenarios_to_netcdf.py --subduction-dir /data/csv/newhebrides2 \
        --poi-file POI_lon_lat_ID.txt --output-dir /data/netcdf

Example (every subfolder of /data/csv that contains scenarios_hmax_*.csv):
    python3 scenarios_to_netcdf.py --root-dir /data/csv \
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

from csv_to_netcdf import is_dart, poi_from_filename, read_poi_file

ID_COLUMN = "scenario_id"
DEFAULT_PREFIX = "scenarios_hmax_"


def read_header(path: Path) -> list[str]:
    header = list(pd.read_csv(path, nrows=0).columns)
    if ID_COLUMN not in header:
        raise SystemExit(f"{path.name}: no '{ID_COLUMN}' column")
    return [c for c in header if c != ID_COLUMN]


def read_scenarios(path: Path, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Returns scenario ids (str, keeps leading zeros) and values of shape (n_columns, n_scenarios)."""
    wanted = {ID_COLUMN, *columns}
    df = pd.read_csv(path, usecols=lambda c: c in wanted, dtype={ID_COLUMN: str})
    missing = sorted(wanted - set(df.columns))
    if missing:
        raise ValueError(f"missing columns {missing}")
    vals = np.stack([pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64) for c in columns])
    return df[ID_COLUMN].to_numpy(dtype=object), vals


def find_files(subduction_dir: Path, prefix: str, index: dict[str, int]) -> tuple[dict[str, Path], int]:
    files: dict[str, Path] = {}
    ignored = 0
    with os.scandir(subduction_dir) as it:
        for e in it:
            if not (e.name.startswith(prefix) and e.name.endswith(".csv")):
                continue
            # prefix is 'scenarios_hmax_'; the rest is '<subduction>_<POI>'
            poi = poi_from_filename(e.name[len(prefix):-4], index)
            if poi is None:
                ignored += 1
            else:
                files[poi] = Path(e.path)
    return files, ignored


def build(args) -> Path:
    subduction_dir = Path(args.subduction_dir)
    subduction = args.subduction or subduction_dir.name
    pois = read_poi_file(Path(args.poi_file))
    if args.max_pois:
        pois = pois.iloc[: args.max_pois]
    index = {p: i for i, p in enumerate(pois["poi"])}
    n_sta = len(pois)

    files, ignored = find_files(subduction_dir, args.prefix, index)
    if not files:
        raise SystemExit(f"No {args.prefix}*.csv matching the POI list in {subduction_dir}")
    missing = [p for p in index if p not in files]
    print(f"[{subduction}] {len(files)}/{n_sta} POIs with a file, {len(missing)} missing, "
          f"{ignored} files ignored (not in POI list)")

    items = sorted(files.items(), key=lambda kv: index[kv[0]])
    columns = read_header(items[0][1])
    sta_cols = [c for c in columns if c.startswith(args.station_prefix)]
    scen_cols = [c for c in columns if c not in sta_cols]
    if not sta_cols:
        raise SystemExit(f"No column starts with '{args.station_prefix}' in {items[0][1].name}")
    print(f"[{subduction}] {len(sta_cols)} per-station columns {sta_cols}; "
          f"{len(scen_cols)} per-scenario columns")

    ref_ids, ref_vals = read_scenarios(items[0][1], columns)
    n_scen = len(ref_ids)
    scen_ref = {c: ref_vals[columns.index(c)] for c in scen_cols}
    print(f"[{subduction}] {n_scen} scenarios per CSV (reference: {items[0][1].name})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.prefix}{subduction}.nc"
    tmp = out.with_suffix(".nc.tmp")

    def load(item):
        try:
            ids, vals = read_scenarios(item[1], sta_cols)
            return ids, vals, item[1].stat().st_size, None
        except Exception as exc:
            return None, None, 0, exc

    bad: list[str] = []
    csv_bytes = 0
    t0 = time.time()
    batch = max(args.workers * 4, 1)
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as ds, ThreadPoolExecutor(args.workers) as pool:
        ds.createDimension("station", n_sta)
        ds.createDimension("scenario", n_scen)

        v = ds.createVariable("station", "i4", ("station",))
        v.long_name = "integer index of the POI in the POI file"
        v[:] = np.arange(n_sta, dtype=np.int32)
        v = ds.createVariable("poi", str, ("station",))
        v.long_name = "POI identifier"
        v[:] = np.array(pois["poi"], dtype=object)
        v = ds.createVariable("is_dart", "i1", ("station",))
        v.long_name = "1 for DART stations"
        v[:] = pois["poi"].map(is_dart).to_numpy(np.int8)
        for name, long_name, units in (("lon", "station_longitude", "degrees_east"),
                                       ("lat", "station_latitude", "degrees_north")):
            v = ds.createVariable(name, "f8", ("station",))
            v.long_name, v.units = long_name, units
            v[:] = pois[name].to_numpy(np.float64)
        v = ds.createVariable(ID_COLUMN, str, ("scenario",))
        v.long_name = "scenario identifier"
        v[:] = ref_ids
        for c in scen_cols:
            v = ds.createVariable(c, "f8", ("scenario",), zlib=True, complevel=args.complevel, shuffle=True)
            v.long_name = f"CSV column {c} (identical for all stations)"
            v[:] = scen_ref[c]

        kw = dict(zlib=True, complevel=args.complevel, shuffle=True,
                  chunksizes=(min(args.station_chunk, n_sta), n_scen), fill_value=np.float32(np.nan))
        if args.sig_digits:
            kw.update(significant_digits=args.sig_digits, quantize_mode="GranularBitRound")
        sta_vars = {}
        for c in sta_cols:
            v = ds.createVariable(c, "f4", ("station", "scenario"), **kw)
            v.units = "m"
            v.long_name = f"maximum tsunami amplitude, CSV column {c}"
            sta_vars[c] = v

        done = 0
        for b in range(0, len(items), batch):
            chunk = items[b: b + batch]
            for (poi, path), (ids, vals, size, exc) in zip(chunk, pool.map(load, chunk)):
                done += 1
                if exc is not None:
                    print(f"[WARN] {path.name}: {exc}")
                    bad.append(poi)
                    continue
                if len(ids) != n_scen or not np.array_equal(ids, ref_ids):
                    print(f"[WARN] {path.name}: scenario_id differ from the first file, skipped")
                    bad.append(poi)
                    continue
                for c, row in zip(sta_cols, vals):
                    sta_vars[c][index[poi], :] = row.astype(np.float32)
                csv_bytes += size
                if done % 2000 == 0:
                    print(f"[{subduction}] {done}/{len(items)} files read ({time.time() - t0:.0f} s)")

        ds.subduction_name = subduction
        ds.source_csv_directory = str(subduction_dir)
        ds.poi_file = str(Path(args.poi_file).resolve())
        ds.significant_digits = int(args.sig_digits)
        ds.pois_without_data = ", ".join(missing + bad)
        ds.history = f"{dt.datetime.now().isoformat(timespec='seconds')} created by scenarios_to_netcdf.py"
    tmp.replace(out)
    print(f"[{subduction}] wrote {out}: {out.stat().st_size / 1e6:.1f} MB; CSV input {csv_bytes / 1e6:.1f} MB; "
          f"{len(missing) + len(bad)} POIs without data ({time.time() - t0:.0f} s)")

    if args.verify:
        verify(out, files, index, columns, sta_cols, scen_cols, args.verify)
    return out


def verify(nc_path: Path, files: dict[str, Path], index: dict[str, int], columns: list[str],
           sta_cols: list[str], scen_cols: list[str], n: int) -> None:
    """Compare random POIs read back from the NetCDF with the original CSVs (all columns)."""
    rng = np.random.default_rng(0)
    pois = sorted(files)
    pick = rng.choice(pois, size=min(n, len(pois)), replace=False)
    worst, bad_rates, bad_ids = 0.0, 0, 0
    with netCDF4.Dataset(nc_path) as ds:
        nc_ids = np.array(ds[ID_COLUMN][:], dtype=object)
        nc_scen = {c: np.asarray(ds[c][:]) for c in scen_cols}
        for poi in pick:
            ids, vals = read_scenarios(files[poi], columns)
            bad_ids += not np.array_equal(ids, nc_ids)
            for c in scen_cols:
                bad_rates += not np.array_equal(vals[columns.index(c)], nc_scen[c], equal_nan=True)
            for c in sta_cols:
                ref = vals[columns.index(c)]
                got = np.asarray(ds[c][index[poi], :], dtype=np.float64)
                ok = np.isfinite(ref) & (ref > 0)
                if np.any(np.isnan(got) != np.isnan(ref)):
                    print(f"[VERIFY] NaN pattern differs for {poi}/{c}")
                if ok.any():
                    worst = max(worst, float(np.max(np.abs(got[ok] - ref[ok]) / ref[ok])))
    print(f"[VERIFY] {nc_path.name}: {len(pick)} POIs, max relative error {worst:.2e}, "
          f"per-scenario columns differing from the stored ones: {bad_rates}, scenario_id mismatches: {bad_ids}")


def has_scenarios(folder: Path, prefix: str) -> bool:
    with os.scandir(folder) as it:
        return any(e.name.startswith(prefix) and e.name.endswith(".csv") for e in it)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--subduction-dir", help="folder with scenarios_hmax_<subduction>_<POI>.csv")
    src.add_argument("--root-dir", help="folder whose subfolders are subductions; all are converted")
    ap.add_argument("--poi-file", required=True, help="headerless: lon lat POI extra")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--subduction", help="subduction name for the output file (default: folder name)")
    ap.add_argument("--prefix", default=DEFAULT_PREFIX,
                    help=f"file name prefix of the CSVs to read (default: {DEFAULT_PREFIX})")
    ap.add_argument("--station-prefix", default="h_max",
                    help="columns starting with this differ per station (default: h_max)")
    ap.add_argument("--sig-digits", type=int, default=0,
                    help="significant decimal digits kept (GranularBitRound); 0 = plain float32 (default: 0)")
    ap.add_argument("--complevel", type=int, default=4, help="zlib level 1-9 (default: 4)")
    ap.add_argument("--station-chunk", type=int, default=1,
                    help="stations per NetCDF chunk; chunks always span all scenarios (default: 1)")
    ap.add_argument("--verify", type=int, default=20, help="POIs re-read and compared with the CSV (0 = off)")
    ap.add_argument("--workers", type=int, default=16, help="parallel CSV readers (I/O bound; default: 16)")
    ap.add_argument("--max-pois", type=int, default=0, help="only the first N POIs of the POI file (testing)")
    args = ap.parse_args()

    if args.root_dir is None:
        build(args)
        return
    if args.subduction:
        ap.error("--subduction only applies to --subduction-dir")
    subs = [d for d in sorted(Path(args.root_dir).iterdir()) if d.is_dir() and has_scenarios(d, args.prefix)]
    if not subs:
        raise SystemExit(f"No subfolder of {args.root_dir} contains {args.prefix}*.csv files")
    print(f"Converting {len(subs)} subductions: {', '.join(d.name for d in subs)}")
    for d in subs:
        args.subduction_dir = str(d)
        build(args)


if __name__ == "__main__":
    main()
