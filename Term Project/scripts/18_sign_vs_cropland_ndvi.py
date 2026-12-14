"""Does the sign of the built-up minus cropland LST difference follow the greenness of the cropland?

Hypothesis (stated before the test): when cropland is green (high NDVI) it is cooler, so built-up cells look warmer relative to it;
when cropland is dry it is hotter, so built-up cells look cooler. Prediction: a POSITIVE relation between cropland NDVI and the
built-up minus cropland difference.

Reads outputs/tables/multi (composites_contrasts.csv, composites_landcover.csv, composites_summary.csv).
Writes outputs/tables/multi/sign_vs_cropland_ndvi.csv and .json and outputs/figures/17_sign_vs_ndvi.png.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import FIG, TAB  # noqa: E402

OUT = TAB / "multi"
SEASONS = ["winter", "spring", "pre-monsoon", "monsoon", "post-monsoon"]
RNG = np.random.default_rng(20261121)


def split(df):
    p = df["composite"].str.split("_", n=1, expand=True)
    df["year"], df["season"] = p[0].astype(int), p[1]
    return df


S = pd.read_csv(OUT / "composites_summary.csv")
S = split(S[S["status"].astype(str).str.startswith("ok")].copy()).set_index("composite")
C = split(pd.read_csv(OUT / "composites_contrasts.csv"))
C = C[C["contrast"] == "Built-up - Cropland"].set_index("composite")
LC = split(pd.read_csv(OUT / "composites_landcover.csv"))
crop = LC[LC["land_cover"] == "Cropland"].set_index("composite")
built = LC[LC["land_cover"] == "Built-up"].set_index("composite")

D = pd.DataFrame({"year": C["year"], "season": C["season"], "n_dates": S["n_dates"], "diff": C["diff"], "ci_low": C["ci_low"],
                  "ci_high": C["ci_high"], "crop_ndvi": crop["ndvi_mean"], "built_ndvi": built["ndvi_mean"],
                  "crop_lst": crop["lst_mean"], "built_lst": built["lst_mean"], "n_crop": crop["n_cells"], "n_built": built["n_cells"],
                  "scene_lst": S["lst_mean"]})
D["se"] = (D["ci_high"] - D["ci_low"]) / (2 * 1.96)
D["ndvi_gap"] = D["crop_ndvi"] - D["built_ndvi"]                      # cropland greener than built-up when positive
D["sign"] = np.where(D["ci_high"] < 0, "-", np.where(D["ci_low"] > 0, "+", "0"))
assert len(D) == 18 and D.notna().all().all()
D = D.sort_values(["year", "season"])


def corr_block(x, y, label):
    r, p = stats.pearsonr(x, y)
    rho, ps = stats.spearmanr(x, y)
    # permutation p-value for r (composites share cells and land cover, so treat all p-values as descriptive)
    perm = np.array([stats.pearsonr(x, RNG.permutation(y))[0] for _ in range(5000)])
    pp = float((np.abs(perm) >= abs(r)).mean())
    boot = []
    for _ in range(5000):
        i = RNG.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            boot.append(stats.pearsonr(x[i], y[i])[0])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(label=label, n=int(len(x)), r=float(r), p_pearson=float(p), p_perm=pp, r_ci_low=float(lo), r_ci_high=float(hi),
                rho=float(rho), p_spearman=float(ps))


res = {}
y, x = D["diff"].to_numpy(), D["crop_ndvi"].to_numpy()
res["all_crop_ndvi"] = corr_block(x, y, "diff vs cropland NDVI, all 18 composites")
res["all_ndvi_gap"] = corr_block(D["ndvi_gap"].to_numpy(), y, "diff vs NDVI gap (cropland - built-up), all 18")
res["all_crop_lst"] = corr_block(D["crop_lst"].to_numpy(), y, "diff vs cropland LST (mechanism check), all 18")
res["all_scene_lst"] = corr_block(D["scene_lst"].to_numpy(), y, "diff vs scene mean LST (competing explanation: season heat), all 18")
res["all_built_ndvi"] = corr_block(D["built_ndvi"].to_numpy(), y, "diff vs built-up NDVI (negative control), all 18")

# weighted OLS (weights = 1 / se^2 of the contrast) and season fixed effects
X = sm.add_constant(D[["crop_ndvi"]])
wls = sm.WLS(D["diff"], X, weights=1 / D["se"] ** 2).fit()
res["wls_crop_ndvi"] = dict(slope=float(wls.params["crop_ndvi"]), ci_low=float(wls.conf_int().loc["crop_ndvi", 0]),
                            ci_high=float(wls.conf_int().loc["crop_ndvi", 1]), p=float(wls.pvalues["crop_ndvi"]), r2=float(wls.rsquared))
ols = sm.OLS(D["diff"], X).fit()
res["ols_crop_ndvi"] = dict(slope=float(ols.params["crop_ndvi"]), ci_low=float(ols.conf_int().loc["crop_ndvi", 0]),
                            ci_high=float(ols.conf_int().loc["crop_ndvi", 1]), p=float(ols.pvalues["crop_ndvi"]), r2=float(ols.rsquared))
Xfe = pd.get_dummies(D["season"]).astype(float)
Xfe["crop_ndvi"] = D["crop_ndvi"]
fe = sm.OLS(D["diff"], Xfe).fit()
res["season_fe_crop_ndvi"] = dict(slope=float(fe.params["crop_ndvi"]), ci_low=float(fe.conf_int().loc["crop_ndvi", 0]),
                                  ci_high=float(fe.conf_int().loc["crop_ndvi", 1]), p=float(fe.pvalues["crop_ndvi"]), df=int(fe.df_resid))
# how much do the season means alone explain?
fe0 = sm.OLS(D["diff"], pd.get_dummies(D["season"]).astype(float)).fit()
res["season_only_r2"], res["season_plus_ndvi_r2"], res["ndvi_only_r2"] = float(fe0.rsquared), float(fe.rsquared), float(ols.rsquared)

# within the pre-monsoon (season held fixed, 10 years)
pm = D[D["season"] == "pre-monsoon"]
res["pre_monsoon_crop_ndvi"] = corr_block(pm["crop_ndvi"].to_numpy(), pm["diff"].to_numpy(), "diff vs cropland NDVI, 10 pre-monsoon years")
# within the seasonal composites of the two years (year held fixed is not possible with 2 per season; use year-centred values)
sea = D[D["year"].isin([2024, 2025])].copy()
sea["d_c"], sea["x_c"] = sea["diff"] - sea.groupby("year")["diff"].transform("mean"), sea["crop_ndvi"] - sea.groupby("year")["crop_ndvi"].transform("mean")
res["seasonal_year_centred"] = corr_block(sea["x_c"].to_numpy(), sea["d_c"].to_numpy(), "year-centred, 10 seasonal composites of 2024-2025")

# leave-one-composite-out stability of the main correlation
loo = [stats.pearsonr(np.delete(x, i), np.delete(y, i))[0] for i in range(len(x))]
res["loo_r_min"], res["loo_r_max"] = float(min(loo)), float(max(loo))
# where do the three significantly positive composites and the null one rank in cropland NDVI (1 = greenest)?
rank = D["crop_ndvi"].rank(ascending=False).astype(int)
res["rank_of_positive_or_null"] = {k: int(rank[k]) for k in D.index[D["sign"] != "-"]}
res["sign_counts"] = D["sign"].value_counts().to_dict()
res["crop_ndvi_by_sign"] = D.groupby("sign")["crop_ndvi"].agg(["mean", "min", "max", "count"]).round(3).to_dict("index")

# internal-consistency check: if cropland greenness cools cropland and built-up greenness cools built-up, the two NDVI terms should have
# opposite signs (crop +, built-up -) in a joint model of the difference. They are strongly collinear (both follow the season), so read with care.
J = sm.OLS(D["diff"], sm.add_constant(D[["crop_ndvi", "built_ndvi"]])).fit()
res["joint_crop_built_ndvi"] = dict(b_crop=float(J.params["crop_ndvi"]), p_crop=float(J.pvalues["crop_ndvi"]), b_built=float(J.params["built_ndvi"]),
                                    p_built=float(J.pvalues["built_ndvi"]), r2=float(J.rsquared),
                                    r_between_predictors=float(np.corrcoef(D["crop_ndvi"], D["built_ndvi"])[0, 1]))
# does the pre-monsoon result hinge on the single greenest year (2020)?
pm9 = pm.drop(index="2020_pre-monsoon")
res["pre_monsoon_without_2020"] = corr_block(pm9["crop_ndvi"].to_numpy(), pm9["diff"].to_numpy(), "10 pre-monsoon years without 2020 (n = 9)")
# the cropland NDVI at which the fitted difference crosses zero, and the composites that break the pattern
res["crossover_crop_ndvi"] = float(-ols.params["const"] / ols.params["crop_ndvi"])
resid = ols.resid
res["largest_residuals"] = {k: round(float(v), 2) for k, v in resid.reindex(resid.abs().sort_values(ascending=False).index)[:4].items()}
res["mean_crop_ndvi_pre_monsoon"] = float(pm["crop_ndvi"].mean())
res["mean_crop_ndvi_other"] = float(D[D["season"] != "pre-monsoon"]["crop_ndvi"].mean())

D.round(4).to_csv(OUT / "sign_vs_cropland_ndvi.csv")
(OUT / "sign_vs_cropland_ndvi.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

# ------------------------------------------------------------------ figure
COL = {"winter": "#4c72b0", "spring": "#55a868", "pre-monsoon": "#dd8452", "monsoon": "#8172b3", "post-monsoon": "#937860"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
for s_ in SEASONS:
    d = D[D["season"] == s_]
    a1.errorbar(d["crop_ndvi"], d["diff"], yerr=[d["diff"] - d["ci_low"], d["ci_high"] - d["diff"]], fmt="none", ecolor=COL[s_], alpha=0.5, capsize=2)
    for sign_, mk in (("-", "o"), ("+", "^"), ("0", "s")):
        dd = d[d["sign"] == sign_]
        a1.scatter(dd["crop_ndvi"], dd["diff"], color=COL[s_], marker=mk, s=60, edgecolor="black", linewidth=0.6, zorder=3,
                   label=s_ if sign_ == "-" else None)
for lab, r_ in D.iterrows():
    if r_["sign"] != "-":
        a1.annotate(lab.replace("_", " "), (r_["crop_ndvi"], r_["diff"]), textcoords="offset points", xytext=(6, 5), fontsize=8)
xs = np.linspace(D["crop_ndvi"].min(), D["crop_ndvi"].max(), 50)
a1.plot(xs, ols.params["const"] + ols.params["crop_ndvi"] * xs, "k--", lw=1)
a1.axhline(0, color="black", lw=0.8)
a1.set_xlabel("Mean NDVI of cropland cells"), a1.set_ylabel("Built-up minus cropland LST (°C)")
a1.set_title(f"(a) r = {res['all_crop_ndvi']['r']:.2f} (95% CI {res['all_crop_ndvi']['r_ci_low']:.2f} to {res['all_crop_ndvi']['r_ci_high']:.2f}); "
             f"circles: cooler, triangles: warmer, square: no difference", fontsize=8.5)
a1.legend(fontsize=8, title="season", title_fontsize=8, loc="upper left")
a1.grid(alpha=0.25)
a2.scatter(pm["crop_ndvi"], pm["diff"], color=COL["pre-monsoon"], s=60, edgecolor="black", zorder=3)
a2.errorbar(pm["crop_ndvi"], pm["diff"], yerr=[pm["diff"] - pm["ci_low"], pm["ci_high"] - pm["diff"]], fmt="none", ecolor="grey", alpha=0.6, capsize=2)
for lab, r_ in pm.iterrows():
    a2.annotate(str(int(r_["year"])), (r_["crop_ndvi"], r_["diff"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
a2.axhline(0, color="black", lw=0.8)
a2.set_xlabel("Mean NDVI of cropland cells"), a2.set_ylabel("Built-up minus cropland LST (°C)")
a2.set_title(f"(b) Pre-monsoon years only (season held fixed): r = {res['pre_monsoon_crop_ndvi']['r']:.2f}, n = 10; "
             f"without 2020: r = {res['pre_monsoon_without_2020']['r']:.2f}, n = 9", fontsize=8.5)
a2.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "17_sign_vs_ndvi.png", dpi=140)
plt.close(fig)

pd.set_option("display.width", 200)
print(D[["n_dates", "diff", "ci_low", "ci_high", "sign", "crop_ndvi", "built_ndvi", "ndvi_gap", "crop_lst", "built_lst", "scene_lst"]].round(3).to_string())
print(json.dumps({k: v for k, v in res.items()}, indent=1)[:6000])
