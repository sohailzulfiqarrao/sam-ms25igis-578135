"""Analysis of the Landsat-minus-MODIS offset (reads the cell table written by 19_modis_offset.py).

Adds the 8-day Terra products MOD11A2 (same split-window algorithm as MOD11A1) and MOD21A2 (temperature-emissivity separation) as a
third and fourth reference, then tests the candidate causes: overpass time, MODIS view angle, emissivity, the Landsat atmospheric
correction, surface type and temperature.

Outputs: outputs/tables/multi/modis_offset_summary.json, modis_offset_dates_ext.csv, outputs/figures/18_modis_offset.png
"""
import os
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_var, None)

import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import planetary_computer as pc  # noqa: E402
from rasterio.transform import Affine  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import pipeline as P  # noqa: E402
from common import FIG, TAB  # noqa: E402

OUT = TAB / "multi"
RNG = np.random.default_rng(20261121)
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "pre-monsoon", 6: "pre-monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon", 10: "post-monsoon", 11: "post-monsoon"}
COL = {"winter": "#4c72b0", "spring": "#55a868", "pre-monsoon": "#dd8452", "monsoon": "#8172b3", "post-monsoon": "#937860"}


def period_start(item):
    tag = item.id.split(".")[1]                                   # e.g. A2025169
    return date(int(tag[1:5]), 1, 1) + timedelta(days=int(tag[5:]) - 1)


def eight_day(d, prefix, lst_key, grid):
    day = date.fromisoformat(d)
    s = P.catalog().search(collections=[f"modis-{prefix[3:]}-061"], bbox=P.BBOX,
                           datetime=f"{(day - timedelta(days=9)).isoformat()}T00:00:00Z/{d}T23:59:59Z")
    for it in s.items():
        if it.id.startswith(prefix) and 0 <= (day - period_start(it)).days <= 7:
            T1, w1, h1 = grid
            lst = P.read_window(pc.sign(it.assets[lst_key].href), T1, w1, h1).astype(float)
            qc = P.read_window(pc.sign(it.assets["QC_Day"].href), T1, w1, h1, nodata=255, src_nodata=254)
            return np.where((lst > 0) & ((qc.astype(int) & 3) == 0), lst * 0.02 - 273.15, np.nan), it.id
    return None, None


def within(df, y, x):
    """Within-date slope (date fixed effects) with a date-cluster bootstrap interval."""
    d = df[[y, x, "date"]].dropna().copy()
    d["yy"], d["xx"] = d[y] - d.groupby("date")[y].transform("mean"), d[x] - d.groupby("date")[x].transform("mean")
    slope = float((d["xx"] * d["yy"]).sum() / (d["xx"] ** 2).sum())
    dates = d["date"].unique()
    groups = {k: g for k, g in d.groupby("date")}
    boots = []
    for _ in range(1000):
        pick = RNG.choice(dates, len(dates))
        g = pd.concat([groups[k] for k in pick])
        boots.append((g["xx"] * g["yy"]).sum() / (g["xx"] ** 2).sum())
    r = float(np.corrcoef(d["xx"], d["yy"])[0, 1])
    return dict(slope=slope, ci_low=float(np.percentile(boots, 2.5)), ci_high=float(np.percentile(boots, 97.5)), r_within=r, n=int(len(d)))


def main():
    C = pd.read_csv(OUT / "modis_offset_cells.csv")
    C["bias"] = C["st"] - C["modis"]
    C["dt_cell"] = C["landsat_time"] - C["view_time"]
    C["abs_angle"] = C["view_angle"].abs()
    C["season"] = C["date"].map(lambda s: SEASON[int(s[5:7])])
    # 8-day products on the same 1 km grid
    T, w, h = P.master_grid()
    x0, y1 = T.c, T.f
    left, right = math.floor(x0 / 1000) * 1000, math.ceil((x0 + w * P.RES) / 1000) * 1000
    bottom, top = math.floor((y1 - h * P.RES) / 1000) * 1000, math.ceil(y1 / 1000) * 1000
    grid = (Affine(1000, 0, left, 0, -1000, top), (right - left) // 1000, (top - bottom) // 1000)
    m11a2, m21a2, ids = [], [], {}
    for d, g in C.groupby("date", sort=True):
        a, ia = eight_day(d, "MOD11A2", "LST_Day_1km", grid)
        b, ib = eight_day(d, "MOD21A2", "LST_Day_1KM", grid)
        r_ = (grid[2] - 1) - g["iy"].to_numpy()
        m11a2.append(pd.Series(a[r_, g["ix"].to_numpy()] if a is not None else np.nan, index=g.index))
        m21a2.append(pd.Series(b[r_, g["ix"].to_numpy()] if b is not None else np.nan, index=g.index))
        ids[d] = (ia, ib)
        print(f"  {d}: {ia} | {ib}", flush=True)
    C["m11a2"], C["m21a2"] = pd.concat(m11a2), pd.concat(m21a2)

    S = {}
    S["pooled"] = dict(n_cells=int(len(C)), n_dates=int(C["date"].nunique()),
                       bias_st_minus_modis=float(C["bias"].mean()), bias_bt_minus_modis=float((C["bt"] - C["modis"]).mean()),
                       st_minus_bt=float((C["st"] - C["bt"]).mean()), emissivity_swap_effect=float((C["st"] - C["st_alt"]).mean()),
                       st_alt_minus_modis=float((C["st_alt"] - C["modis"]).mean()), recompute_minus_product=float((C["st_calc"] - C["st"]).mean()),
                       eps_landsat=float(C["eps_l"].mean()), emis31_modis=float(C["e31"].mean()), emis32_modis=float(C["e32"].mean()),
                       atran=float(C["atran"].mean()), st_uncertainty_k=float(C["stqa"].mean()))
    D = C.groupby("date").agg(n=("bias", "size"), bias=("bias", "mean"), bt_minus_modis=("bt", lambda s: float((s - C.loc[s.index, "modis"]).mean())),
                              st_minus_bt=("st", lambda s: float((s - C.loc[s.index, "bt"]).mean())), atran=("atran", "mean"), urad=("urad", "mean"),
                              drad=("drad", "mean"), stqa=("stqa", "mean"), landsat_time=("landsat_time", "mean"), view_time=("view_time", "mean"),
                              view_angle=("abs_angle", "mean"), st=("st", "mean"), modis=("modis", "mean"), season=("season", "first")).reset_index()
    D["dt"] = D["landsat_time"] - D["view_time"]
    D["opacity"] = 1 - D["atran"]
    D.to_csv(OUT / "modis_offset_dates_ext.csv", index=False)

    # --- 8-day products: do the two MODIS algorithms differ?
    both = C.dropna(subset=["m11a2", "m21a2"])
    S["eight_day"] = dict(n_cells=int(len(both)), n_dates=int(both["date"].nunique()),
                          mod21_minus_mod11=float((both["m21a2"] - both["m11a2"]).mean()),
                          landsat_minus_mod11a2=float((both["st"] - both["m11a2"]).mean()),
                          landsat_minus_mod21a2=float((both["st"] - both["m21a2"]).mean()),
                          landsat_minus_mod11a1=float(both["bias"].mean()),
                          bt_minus_mod11a2=float((both["bt"] - both["m11a2"]).mean()), bt_minus_mod21a2=float((both["bt"] - both["m21a2"]).mean()),
                          r_landsat_mod21a2=float(np.corrcoef(both["st"], both["m21a2"])[0, 1]), r_landsat_mod11a2=float(np.corrcoef(both["st"], both["m11a2"])[0, 1]))
    D2 = both.groupby("date").apply(lambda g: pd.Series(dict(mod21_minus_mod11=(g["m21a2"] - g["m11a2"]).mean(), landsat_minus_mod21a2=(g["st"] - g["m21a2"]).mean(),
                                                               landsat_minus_mod11a2=(g["st"] - g["m11a2"]).mean())), include_groups=False)
    S["eight_day_by_date"] = D2.round(2).to_dict("index")

    # --- overpass time
    r_dt = float(np.corrcoef(D["dt"], D["bias"])[0, 1])
    sl = np.polyfit(D["dt"], D["bias"], 1)
    close = D[D["dt"].abs() < 0.35]
    S["timing"] = dict(per_date_r=r_dt, per_date_slope_c_per_h=float(sl[0]), per_date_intercept=float(sl[1]),
                       landsat_time_mean=float(D["landsat_time"].mean()), view_time_mean=float(D["view_time"].mean()), dt_mean_h=float(D["dt"].mean()),
                       dt_min=float(D["dt"].min()), dt_max=float(D["dt"].max()), n_dates_within_20min=int(len(close)),
                       bias_on_dates_within_20min=close[["date", "dt", "bias", "season"]].round(2).to_dict("records"),
                       mean_bias_dates_within_20min=float(close["bias"].mean()),
                       within_date_cell_slope=within(C, "bias", "dt_cell"))
    # --- view angle, surface type, temperature (all within date)
    S["within_date"] = {k: within(C, "bias", k) for k in ("abs_angle", "ndvi", "bare_frac", "built_frac", "crop_frac", "tree_frac", "elev", "st", "atran", "stqa")}
    S["by_season"] = D.groupby("season").agg(n_dates=("date", "size"), bias=("bias", "mean"), st_minus_bt=("st_minus_bt", "mean"), bt_minus_modis=("bt_minus_modis", "mean"),
                                             atran=("atran", "mean"), dt=("dt", "mean")).round(2).to_dict("index")
    S["atmosphere"] = dict(r_bias_vs_opacity=float(np.corrcoef(D["opacity"], D["bias"])[0, 1]), r_correction_vs_opacity=float(np.corrcoef(D["opacity"], D["st_minus_bt"])[0, 1]),
                           r_bias_vs_correction=float(np.corrcoef(D["st_minus_bt"], D["bias"])[0, 1]), r_bias_vs_bt_minus_modis=float(np.corrcoef(D["bt_minus_modis"], D["bias"])[0, 1]),
                           atran_range=[float(D["atran"].min()), float(D["atran"].max())],
                           st_minus_bt_range=[float(D["st_minus_bt"].min()), float(D["st_minus_bt"].max())])
    # budget of the mean offset (deg C)
    p = S["pooled"]
    S["budget"] = dict(total=p["bias_st_minus_modis"], emissivity_swap=p["emissivity_swap_effect"], remaining_after_emissivity=p["st_alt_minus_modis"],
                       landsat_atmospheric_and_emissivity_correction=p["st_minus_bt"], landsat_bt_minus_modis=p["bias_bt_minus_modis"])
    (OUT / "modis_offset_summary.json").write_text(json.dumps(S, indent=2, default=float), encoding="utf-8")

    # ------------------------------------------------------------------ figure
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9))
    a = ax[0, 0]
    labels = ["Landsat ST\nminus MODIS", "Emissivity\n(MODIS band 31)", "Landsat BT\n(no correction)\nminus MODIS", "Landsat\ncorrection\n(ST minus BT)"]
    vals = [p["bias_st_minus_modis"], p["emissivity_swap_effect"], p["bias_bt_minus_modis"], p["st_minus_bt"]]
    a.bar(range(4), vals, color=["#c44e52", "#8172b3", "#4c72b0", "#dd8452"])
    for i, v in enumerate(vals):
        a.text(i, v + 0.15, f"{v:+.1f}", ha="center", fontsize=10)
    a.axhline(0, color="black", lw=0.8)
    a.set_xticks(range(4), labels, fontsize=8.5)
    a.set_ylabel("Mean difference (°C)")
    a.set_title("(a) Where the offset sits: mean over 16 dates", fontsize=10)
    a = ax[0, 1]
    for s_, g in D.groupby("season"):
        a.scatter(g["dt"], g["bias"], color=COL[s_], s=55, edgecolor="black", linewidth=0.5, label=s_, zorder=3)
    for _, r in D.iterrows():
        a.annotate(r["date"][2:], (r["dt"], r["bias"]), textcoords="offset points", xytext=(4, 3), fontsize=6.5)
    xs = np.linspace(D["dt"].min(), D["dt"].max(), 10)
    a.plot(xs, sl[0] * xs + sl[1], "k--", lw=1)
    a.set_xlabel("Landsat minus MODIS observation time (h)"), a.set_ylabel("Landsat minus MODIS LST (°C)")
    a.set_title(f"(b) Overpass time: r = {r_dt:.2f}; bias stays large when times match", fontsize=10)
    a.legend(fontsize=7.5)
    a.grid(alpha=0.25)
    a = ax[1, 0]
    for s_, g in D.groupby("season"):
        a.scatter(g["st_minus_bt"], g["bias"], color=COL[s_], s=55, edgecolor="black", linewidth=0.5, zorder=3)
    lo, hi = D["st_minus_bt"].min() - 0.5, D["st_minus_bt"].max() + 0.5
    a.plot([lo, hi], [lo, hi], "r:", lw=1, label="1:1 (offset = Landsat correction)")
    a.set_xlabel("Landsat atmospheric + emissivity correction, ST minus BT (°C)"), a.set_ylabel("Landsat ST minus MODIS (°C)")
    a.set_title(f"(c) The offset follows the Landsat correction (r = {S['atmosphere']['r_bias_vs_correction']:.2f})", fontsize=10)
    a.legend(fontsize=7.5)
    a.grid(alpha=0.25)
    a = ax[1, 1]
    e = S["eight_day"]
    labs = ["MOD21A2\nminus MOD11A2", "Landsat ST\nminus MOD11A2", "Landsat ST\nminus MOD21A2"]
    v = [e["mod21_minus_mod11"], e["landsat_minus_mod11a2"], e["landsat_minus_mod21a2"]]
    a.bar(range(3), v, color=["#55a868", "#c44e52", "#8172b3"])
    for i, x_ in enumerate(v):
        a.text(i, x_ + 0.15, f"{x_:+.1f}", ha="center", fontsize=10)
    a.axhline(0, color="black", lw=0.8)
    a.set_xticks(range(3), labs, fontsize=8.5)
    a.set_ylabel("Mean difference (°C)")
    a.set_title(f"(d) Two MODIS algorithms (8-day), {e['n_cells']} cell-dates", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "18_modis_offset.png", dpi=140)
    plt.close(fig)
    print(json.dumps({k: S[k] for k in ("pooled", "eight_day", "timing", "atmosphere", "budget")}, indent=1, default=float)[:5000])
    print(json.dumps(S["within_date"], indent=1)[:3000])
    print(json.dumps(S["by_season"], indent=1))


if __name__ == "__main__":
    main()
