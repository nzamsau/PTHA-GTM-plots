"""Scan every Green's-function pickle (out_ts_new_th.pkl) of all subductions for anomalies.

Expected layout (change with --set-glob / --set-regex / --unit-glob if yours differs):
    <root>/GF2_<variant>_<subduction>/<subduction>/GF2/slip_taper_geo_<NNN>_hysea/out_ts_new_th.pkl

Usage:
    python3 scan_gf_all.py --root /path/to/ChEESE2_subductions_GF2 --out gf_scan --procs 4
    (or set the environment variable GF_ROOT instead of --root)

Per file  -> <out>/files_<variant>_<subduction>.csv
Per POI   -> <out>/pois_<variant>_<subduction>.csv   (only POIs that look suspicious)
Directories already scanned (both CSVs present) are skipped, so the job can be resubmitted.
Requires: python3, numpy, pandas.  Then run summarize_gf_scan.py --out <out>.
"""
import argparse
import glob
import os
import pickle
import re
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

CONST_PTP = 1e-12      # series with peak-to-peak below this is constant
BIG_M = 10.0           # suspicious unit-source amplitude
HUGE_M = 100.0         # certainly unphysical
SAME_DIGITS = 6        # significant digits used to compare POI maxima across files


def scan_file(path):
    n = int(re.search(r"geo_(\d+)_hysea", path).group(1))
    row = {"gf_index": n, "file_mb": round(os.path.getsize(path) / 1e6, 2), "error": ""}
    try:
        with open(path, "rb") as fh:
            o = pickle.load(fh)
        ids = np.array(sorted(k for k in o if not isinstance(k, str)), dtype=np.int64)
        mx = np.empty(len(ids))
        ptp = np.empty(len(ids))
        ln = np.empty(len(ids), dtype=np.int64)
        first = np.empty(len(ids))
        nonfin = 0
        masked = 0
        for j, k in enumerate(ids):
            s = o[k]
            masked += int(np.ma.count_masked(s))
            a = np.ma.filled(s.astype(float), np.nan)
            nonfin += int((~np.isfinite(a)).sum())
            ln[j] = len(a)
            if len(a) == 0 or np.all(np.isnan(a)):
                mx[j] = ptp[j] = first[j] = np.nan
                continue
            mx[j] = np.nanmax(np.abs(a))
            ptp[j] = np.nanmax(a) - np.nanmin(a)
            first[j] = a[0]
        row.update(
            ntimes=int(o.get("ntimes", -1)),
            npois=len(ids),
            max_abs_eta=float(np.nanmax(mx)) if len(mx) else np.nan,
            median_poi_max=float(np.nanmedian(mx)) if len(mx) else np.nan,
            n_poi_gt_10m=int((mx > BIG_M).sum()),
            n_poi_gt_100m=int((mx > HUGE_M).sum()),
            n_poi_constant=int((ptp <= CONST_PTP).sum()),
            n_poi_len_lt_100=int((ln < 100).sum()),
            n_poi_nonfinite=int(nonfin),
            n_masked_samples=int(masked),
            n_poi_abs_first_gt_1m=int((np.abs(first) > 1.0).sum()),
        )
        return row, (n, ids, mx, ptp)
    except Exception as e:
        row["error"] = repr(e)[:200]
        return row, None


def analyse_dir(files, out_dir, tag, procs):
    t0 = time.time()
    rows, parts = [], []
    with Pool(procs) as pl:
        for r, p in pl.imap_unordered(scan_file, files, chunksize=1):
            rows.append(r)
            if p is not None:
                parts.append(p)
    df = pd.DataFrame(rows).sort_values("gf_index")

    # cross-file POI analysis
    pois = pd.DataFrame(columns=["poi_id", "n_files", "n_constant", "const_value", "n_gt_100m",
                                 "n_gt_10m", "top_value", "n_files_top_value", "frac_same", "max_abs_eta"])
    if parts:
        pid = np.concatenate([p[1] for p in parts])
        mx = np.concatenate([p[2] for p in parts])
        ptp = np.concatenate([p[3] for p in parts])
        d = pd.DataFrame({"poi_id": pid, "mx": mx, "const": ptp <= CONST_PTP})
        with np.errstate(divide="ignore", invalid="ignore"):
            dig = SAME_DIGITS - 1 - np.floor(np.log10(np.where(mx > 0, mx, 1.0)))
            d["key"] = np.round(mx * 10.0 ** dig) / 10.0 ** dig
        out = []
        nfiles = len(parts)
        for poi, g in d.groupby("poi_id"):
            nf = len(g)
            top, ntop = Counter(g["key"].round(12)).most_common(1)[0]
            nconst = int(g["const"].sum())
            ngt100 = int((g["mx"] > HUGE_M).sum())
            ngt10 = int((g["mx"] > BIG_M).sum())
            frac = ntop / nf
            same_flag = nf >= 3 and frac >= 0.5
            if nconst or ngt100 or ngt10 or same_flag:
                out.append((int(poi), nf, nconst, float(g.loc[g["const"], "mx"].iloc[0]) if nconst else np.nan,
                            ngt100, ngt10, float(top), int(ntop), round(frac, 3), float(g["mx"].max())))
        if out:
            pois = pd.DataFrame(out, columns=pois.columns)
    df.to_csv(os.path.join(out_dir, "files_%s.csv" % tag), index=False)
    pois.to_csv(os.path.join(out_dir, "pois_%s.csv" % tag), index=False)
    print("%s: %d files, %d errors, %d flagged POIs, %.0fs" %
          (tag, len(df), int((df.error != "").sum()), len(pois), time.time() - t0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("GF_ROOT"),
                    help="folder containing the GF2_<variant>_<subduction> folders (or env GF_ROOT)")
    ap.add_argument("--out", default="gf_scan", help="output folder for the CSV files")
    ap.add_argument("--procs", type=int, default=4, help="parallel worker processes (<= allocated CPUs)")
    ap.add_argument("--only", default="", help="substring filter on '<variant>_<subduction>'")
    ap.add_argument("--set-glob", default="GF2_*", help="glob (inside --root) selecting the subduction folders")
    ap.add_argument("--set-regex", default=r"GF2_(GEBCO|SRTM)_(\w+)",
                    help="regex with 2 groups (variant, subduction) matched against the folder name")
    ap.add_argument("--unit-glob", default="*/GF2/slip_taper_geo_*_hysea",
                    help="glob (inside a subduction folder) selecting the unit-source folders")
    a = ap.parse_args()
    if not a.root or not os.path.isdir(a.root):
        ap.error("--root (or env GF_ROOT) must be an existing directory, got: %r" % a.root)
    os.makedirs(a.out, exist_ok=True)

    inventory = []
    for d in sorted(glob.glob(os.path.join(a.root, a.set_glob))):
        m = re.fullmatch(a.set_regex, os.path.basename(d))
        if not m:
            continue
        tag = "%s_%s" % m.groups()
        dirs = glob.glob(os.path.join(d, a.unit_glob))
        files = sorted(p for p in (os.path.join(x, "out_ts_new_th.pkl") for x in dirs) if os.path.isfile(p))
        inventory.append({"tag": tag, "n_dirs": len(dirs), "n_pkl": len(files)})
        if a.only and a.only not in tag:
            continue
        if not files:
            print(tag, "no pickles found", flush=True)
            continue
        if all(os.path.exists(os.path.join(a.out, "%s_%s.csv" % (k, tag))) for k in ("files", "pois")):
            print(tag, "already done", flush=True)
            continue
        analyse_dir(files, a.out, tag, a.procs)
    pd.DataFrame(inventory).to_csv(os.path.join(a.out, "inventory.csv"), index=False)
