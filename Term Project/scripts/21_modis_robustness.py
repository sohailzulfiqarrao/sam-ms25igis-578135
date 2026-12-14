"""Do the paper's main findings survive if MODIS is used instead of Landsat? (reads the 1 km cell table of script 19)

Compares, on the same 1 km cells and dates:
  (1) the built-up minus cropland contrast (cells with at least 50% of one class), Landsat vs MODIS, per date;
  (2) the within-date slope of LST on NDVI, Landsat vs MODIS (the paper's central effect).
Output: outputs/tables/multi/modis_robustness.json and modis_robustness_dates.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import TAB  # noqa: E402

OUT = TAB / "multi"
RNG = np.random.default_rng(20261121)
MIN_CELLS = 10


def slope_within(df, y, x):
    d = df.dropna(subset=[y, x]).copy()
    d["yy"], d["xx"] = d[y] - d.groupby("date")[y].transform("mean"), d[x] - d.groupby("date")[x].transform("mean")
    return float((d["xx"] * d["yy"]).sum() / (d["xx"] ** 2).sum())


def main():
    C = pd.read_csv(OUT / "modis_offset_cells.csv")
    rows = []
    for d, g in C.groupby("date"):
        b, c = g[g["built_frac"] >= 0.5], g[g["crop_frac"] >= 0.5]
        if len(b) < MIN_CELLS or len(c) < MIN_CELLS:
            continue
        rows.append(dict(date=d, n_built=len(b), n_crop=len(c), landsat=b["st"].mean() - c["st"].mean(), modis=b["modis"].mean() - c["modis"].mean(),
                         landsat_bt=b["bt"].mean() - c["bt"].mean()))
    D = pd.DataFrame(rows)
    D["same_sign"] = np.sign(D["landsat"]) == np.sign(D["modis"])
    D.round(3).to_csv(OUT / "modis_robustness_dates.csv", index=False)
    sl, sm = slope_within(C, "st", "ndvi"), slope_within(C, "modis", "ndvi")
    # date-cluster bootstrap for the slope ratio
    dates = C["date"].unique()
    groups = {k: g for k, g in C.groupby("date")}
    ratio = []
    for _ in range(500):
        pick = RNG.choice(dates, len(dates))
        g = pd.concat([groups[k].assign(date=f"{k}_{i}") for i, k in enumerate(pick)])
        ratio.append(slope_within(g, "st", "ndvi") / slope_within(g, "modis", "ndvi"))
    res = dict(n_dates_compared=int(len(D)), n_same_sign=int(D["same_sign"].sum()),
               contrast_corr_across_dates=float(np.corrcoef(D["landsat"], D["modis"])[0, 1]),
               contrast_mean_landsat=float(D["landsat"].mean()), contrast_mean_modis=float(D["modis"].mean()),
               contrast_mean_landsat_bt=float(D["landsat_bt"].mean()),
               slope_lst_on_ndvi_landsat=sl, slope_lst_on_ndvi_modis=sm, slope_ratio_landsat_over_modis=sl / sm,
               slope_ratio_ci=[float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
               spatial_sd_within_date_landsat=float(C.groupby("date")["st"].std().mean()), spatial_sd_within_date_modis=float(C.groupby("date")["modis"].std().mean()),
               spatial_sd_within_date_bt=float(C.groupby("date")["bt"].std().mean()))
    (OUT / "modis_robustness.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(D.round(2).to_string())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
