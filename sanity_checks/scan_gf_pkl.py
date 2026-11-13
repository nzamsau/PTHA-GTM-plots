"""Scan every GF out_ts_new_th.pkl of a subduction and report max(abs(eta)) per unit source."""
import argparse
import os
import pickle
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

BASE = "/leonardo_work/DTGEO_T1_2/ChEESE2_subductions_GF2/GF2_GEBCO_southamerica/southamerica/GF2"


def scan(path):
    n = int(re.search(r"geo_(\d+)_hysea", path).group(1))
    row = {"gf_index": n, "file_mb": round(os.path.getsize(path) / 1e6, 2)}
    try:
        with open(path, "rb") as fh:
            o = pickle.load(fh)
        ids = [k for k in o if not isinstance(k, str)]
        mx = np.array([float(np.nanmax(np.abs(np.ma.filled(o[k].astype(float), np.nan)))) for k in ids])
        ct = np.array([float(o.get("crop_time_%d" % k, np.nan)) for k in ids])
        row.update(
            ntimes=int(o.get("ntimes", -1)),
            npois=len(ids),
            max_abs_eta=float(np.nanmax(mx)) if len(mx) else np.nan,
            median_poi_max=float(np.nanmedian(mx)) if len(mx) else np.nan,
            n_poi_gt_100m=int((mx > 100).sum()),
            n_poi_nonfinite=int((~np.isfinite(mx)).sum()),
            n_crop_time_zero=int((ct == 0).sum()),
            error="",
        )
    except Exception as e:
        row["error"] = repr(e)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="gf_pkl_max_abs_eta_southamerica.csv")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    paths = sorted(
        os.path.join(a.base, d, "out_ts_new_th.pkl")
        for d in os.listdir(a.base)
        if re.fullmatch(r"slip_taper_geo_\d+_hysea", d)
        and os.path.isfile(os.path.join(a.base, d, "out_ts_new_th.pkl"))
    )
    print(len(paths), "pickles", flush=True)
    rows = []
    with Pool(a.procs) as pl:
        for i, r in enumerate(pl.imap_unordered(scan, paths), 1):
            rows.append(r)
            if i % 20 == 0:
                print(i, "done", flush=True)
    df = pd.DataFrame(rows).sort_values("gf_index")
    df.to_csv(a.out, index=False)
    print(df.sort_values("max_abs_eta", ascending=False).head(20).to_string(index=False))
