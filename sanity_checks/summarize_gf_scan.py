"""Summarise the results of scan_gf_all.py: print and save the problematic unit sources and POIs.

Usage: python3 summarize_gf_scan.py --out gf_scan [--ntimes 17281]
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="gf_scan", help="folder written by scan_gf_all.py (--out there)")
ap.add_argument("--ntimes", type=int, default=17281, help="expected number of time samples per series")
args = ap.parse_args()
OUT = args.out
NTIMES = args.ntimes
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 50)

files = []
for f in sorted(glob.glob(os.path.join(OUT, "files_*.csv"))):
    tag = re.fullmatch(r"files_(.*)\.csv", os.path.basename(f)).group(1)
    d = pd.read_csv(f)
    d.insert(0, "tag", tag)
    files.append(d)
files = pd.concat(files, ignore_index=True)
files["error"] = files["error"].fillna("")

inv = pd.read_csv(os.path.join(OUT, "inventory.csv"))
print("subductions scanned:", files.tag.nunique(), " files:", len(files))
print("dirs without pickle:", inv[inv.n_dirs != inv.n_pkl].to_dict("records"))
print("tags with no pickles:", inv[inv.n_pkl == 0].tag.tolist())

ok = files[files.error == ""].copy()
# per-subduction reference: median of the per-POI maxima
ok["ref"] = ok.groupby("tag").median_poi_max.transform("median")
ok["ratio_to_ref"] = ok.median_poi_max / ok.ref
ok["size_rank_low"] = ok.file_mb / ok.groupby("tag").file_mb.transform("median")

flags = pd.DataFrame(index=ok.index)
flags["load_error"] = False
flags["ntimes!=expected"] = ok.ntimes != NTIMES
flags["gt_100m"] = ok.n_poi_gt_100m > 0
flags["nonfinite"] = (ok.n_poi_nonfinite > 0) | (ok.n_masked_samples > 0)
flags["len<100"] = ok.n_poi_len_lt_100 > 0
flags["median_off_10x"] = (ok.ratio_to_ref > 10) | (ok.ratio_to_ref < 0.1)
flags["tiny_file"] = (ok.size_rank_low < 0.02)
problem = ok[flags.any(axis=1)].copy()
problem["why"] = [",".join(flags.columns[flags.loc[i].values]) for i in problem.index]
err = files[files.error != ""]

cols = ["tag", "gf_index", "file_mb", "ntimes", "npois", "max_abs_eta", "median_poi_max", "n_poi_gt_100m",
        "n_poi_gt_10m", "n_poi_len_lt_100", "why"]
print("\n=== FILES THAT FAIL TO LOAD ===")
print(err[["tag", "gf_index", "file_mb", "error"]].to_string(index=False) if len(err) else "none")
print("\n=== PROBLEMATIC UNIT SOURCES (files) ===")
print(problem[cols].to_string(index=False) if len(problem) else "none")
problem[cols].to_csv(os.path.join(OUT, "SUMMARY_problem_files.csv"), index=False)
err.to_csv(os.path.join(OUT, "SUMMARY_load_errors.csv"), index=False)

print("\n=== PER-SUBDUCTION OVERVIEW ===")
ov = ok.groupby("tag").agg(n_files=("gf_index", "count"), max_abs_eta=("max_abs_eta", "max"),
                           n_files_gt_10m=("n_poi_gt_10m", lambda s: int((s > 0).sum())),
                           n_files_gt_100m=("n_poi_gt_100m", lambda s: int((s > 0).sum())))
print(ov.to_string())
ov.to_csv(os.path.join(OUT, "SUMMARY_per_subduction.csv"))

pois = []
for f in sorted(glob.glob(os.path.join(OUT, "pois_*.csv"))):
    tag = re.fullmatch(r"pois_(.*)\.csv", os.path.basename(f)).group(1)
    d = pd.read_csv(f)
    d.insert(0, "tag", tag)
    pois.append(d)
pois = pd.concat(pois, ignore_index=True)
print("\n=== SUSPICIOUS POIs: constant series, identical maximum in >=50% of files, or >10 m ===")
print("POIs flagged per subduction:"); print(pois.groupby("tag").size().to_string())
# the same POI id flagged in many subductions with the same value = global artefact
g = pois[pois.n_constant > 0].groupby("poi_id").agg(n_tags=("tag", "nunique"), values=("const_value", lambda s: sorted(set(np.round(s, 5)))[:3]))
print("\nPOIs with constant series, by number of subductions where it happens (top 25):")
print(g.sort_values("n_tags", ascending=False).head(25).to_string())
pois.sort_values(["tag", "poi_id"]).to_csv(os.path.join(OUT, "SUMMARY_suspicious_pois.csv"), index=False)
print("\nPOIs with max > 100 m (any file):")
big = pois[pois.n_gt_100m > 0]
print(big.to_string(index=False) if len(big) else "none")
