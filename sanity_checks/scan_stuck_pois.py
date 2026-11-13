"""For selected POIs, record the series stats in every GEBCO unit-source pickle (long CSV)."""
import glob
import os
import pickle
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = "/leonardo_work/DTGEO_T1_2/ChEESE2_subductions_GF2"
POIS = [104, 202, 208, 220, 238, 266, 281, 368, 1350]


def scan(path):
    m = re.search(r"GF2_GEBCO_(\w+)/.*geo_(\d+)_hysea", path)
    rows = []
    with open(path, "rb") as fh:
        o = pickle.load(fh)
    for p in POIS:
        if p not in o:
            continue
        a = np.ma.filled(o[p].astype(float), np.nan)
        rows.append(dict(subduction=m.group(1), gf_index=int(m.group(2)), poi_id=p, n_samples=len(a),
                         first=a[0], vmin=np.nanmin(a), vmax=np.nanmax(a), max_abs=np.nanmax(np.abs(a)),
                         ptp=np.nanmax(a) - np.nanmin(a)))
    return rows


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(ROOT, "GF2_GEBCO_*", "*", "GF2", "slip_taper_geo_*_hysea", "out_ts_new_th.pkl")))
    print(len(files), "files", flush=True)
    out = []
    with Pool(4) as pl:
        for i, r in enumerate(pl.imap_unordered(scan, files, chunksize=1), 1):
            out.extend(r)
            if i % 200 == 0:
                print(i, "done", flush=True)
    pd.DataFrame(out).sort_values(["poi_id", "subduction", "gf_index"]).to_csv("gf_scan/stuck_pois_GEBCO_per_file.csv", index=False)
    print("written", len(out), flush=True)
