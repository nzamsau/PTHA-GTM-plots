"""Summarise stuck POIs from gf_scan/stuck_pois_GEBCO_per_file.csv -> gf_scan/stuck_pois_GEBCO_summary.csv"""
import pandas as pd

POI_FILE = "../POI_lon_lat_ID_depth_GEBCO.txt"
d = pd.read_csv("gf_scan/stuck_pois_GEBCO_per_file.csv")
# GF 196 of southamerica is corrupt (values ~1e25) and would distort every statistic
d = d[~((d.subduction == "southamerica") & (d.gf_index == 196))]
lines = open(POI_FILE).read().splitlines()

rows = []
for p, g in d.groupby("poi_id"):
    med = g.vmax.median()
    rows.append({
        "poi_id": p,
        "POI_file_line": lines[p - 1].replace("\t", " | "),
        "n_appearances": len(g),
        "n_subductions": g.subduction.nunique(),
        "pct_flat_series": round(100 * (g.ptp <= 1e-12).mean(), 2),
        "value_min_m": g.vmax.min(),
        "value_median_m": med,
        "value_max_m": g.vmax.max(),
        "pct_within_0.01pct_of_median": round(100 * ((g.vmax - med).abs() <= 1e-4 * abs(med)).mean(), 2),
        "pct_within_0.1pct_of_median": round(100 * ((g.vmax - med).abs() <= 1e-3 * abs(med)).mean(), 2),
        "pct_within_1pct_of_median": round(100 * ((g.vmax - med).abs() <= 1e-2 * abs(med)).mean(), 2),
        "pct_within_5pct_of_median": round(100 * ((g.vmax - med).abs() <= 5e-2 * abs(med)).mean(), 2),
    })
s = pd.DataFrame(rows)
s.to_csv("gf_scan/stuck_pois_GEBCO_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(s.drop(columns="POI_file_line").to_string(index=False))
print(s[["poi_id", "POI_file_line"]].to_string(index=False))
