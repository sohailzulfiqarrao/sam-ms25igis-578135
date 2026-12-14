"""OLS, spatial diagnostics, spatial lag/error models, random forest with spatial cross-validation,
and sensitivity checks on the 500 m grid.

Equivalent ArcGIS Pro tools: Generalized Linear Regression / OLS, Spatial Autocorrelation (Moran's I),
Forest-based Classification and Regression.

Outputs (outputs/tables): ols_coefficients.csv, spatial_models.csv, spatial_model_coefs.csv, model_cv.csv,
rf_importance.csv, sensitivity.csv, cell_results.csv, results_models.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL, PREDICTORS, TAB, Y, design, knn_weights, load_cells, save_json  # noqa: E402

import esda  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import spreg  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402
from statsmodels.stats.diagnostic import het_breuschpagan  # noqa: E402
from statsmodels.stats.outliers_influence import variance_inflation_factor  # noqa: E402
from statsmodels.stats.stattools import jarque_bera  # noqa: E402


def moran(values, w, seed=0):
    np.random.seed(seed)
    m = esda.Moran(np.asarray(values, float).ravel(), w, permutations=999)
    return dict(I=float(m.I), z=float(m.z_sim), p=float(m.p_sim))


def fit_ols(df, cols):
    X = sm.add_constant(design(df, cols))
    return sm.OLS(df[Y], X).fit(), X


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def r2(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2))


def make_rf():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.6, n_jobs=-1, random_state=0)


def main():
    results = {}
    cells = load_cells()
    dom = cells[cells["primary"]].reset_index(drop=True)
    results["n_all_cells"], results["n_primary"] = len(cells), len(dom)
    print(f"All cells: {len(cells)} | primary domain (slope <= 10 deg): {len(dom)}")

    # ------------------------------------------------------------------ OLS
    ols, X = fit_ols(dom, PREDICTORS)
    coef = pd.DataFrame({"term": X.columns, "label": ["Intercept"] + [LABEL[c] for c in PREDICTORS],
                         "coef": ols.params.values, "se": ols.bse.values, "t": ols.tvalues.values,
                         "p": ols.pvalues.values,
                         "vif": [np.nan] + [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]})
    coef.to_csv(TAB / "ols_coefficients.csv", index=False)
    bp = het_breuschpagan(ols.resid, X, robust=True)
    jb = jarque_bera(ols.resid)
    w = knn_weights(dom)
    mor_y, mor_res = moran(dom[Y], w), moran(ols.resid, w)
    results["ols"] = dict(n=int(ols.nobs), r2=ols.rsquared, adj_r2=ols.rsquared_adj, aic=ols.aic,
                          rmse=rmse(dom[Y], ols.fittedvalues), koenker_bp_p=float(bp[1]), jarque_bera_p=float(jb[1]),
                          moran_lst=mor_y, moran_resid=mor_res, max_vif=float(coef["vif"].max()))
    print("\n== OLS (primary domain) ==")
    print(coef.round(4).to_string(index=False))
    print(f"R2 {ols.rsquared:.3f} adj {ols.rsquared_adj:.3f} | Koenker BP p={bp[1]:.3g} | JB p={jb[1]:.3g}")
    print(f"Moran's I  LST: {mor_y['I']:.3f} (p={mor_y['p']:.3f})   OLS residuals: {mor_res['I']:.3f} (p={mor_res['p']:.3f})")

    corr = dom[[Y, "NDVI", "NDBI", "MNDWI", "BUILT_FRAC", "ELEV", "SLOPE"]].corr()
    corr.to_csv(TAB / "correlations_primary.csv")
    print("\nCorrelations (primary domain):")
    print(corr.round(2).to_string())

    # ------------------------------------------- spatial diagnostics + lag/error
    yv, Xv = dom[[Y]].to_numpy(), design(dom).to_numpy()
    o = spreg.OLS(yv, Xv, w=w, spat_diag=True, moran=True, name_y=Y, name_x=PREDICTORS)
    results["lm_tests"] = {k: dict(stat=float(getattr(o, k)[0]), p=float(getattr(o, k)[1]))
                           for k in ("lm_lag", "lm_error", "rlm_lag", "rlm_error")}
    print("\nLM diagnostics:", {k: (round(v["stat"], 1), v["p"]) for k, v in results["lm_tests"].items()})

    models = {"Spatial lag (ML)": spreg.ML_Lag(yv, Xv, w, name_y=Y, name_x=PREDICTORS),
              "Spatial error (ML)": spreg.ML_Error(yv, Xv, w, name_y=Y, name_x=PREDICTORS)}
    summary = [dict(model="OLS", spatial_param=np.nan, loglik=ols.llf, aic=ols.aic,
                    resid_moran_I=mor_res["I"], resid_moran_p=mor_res["p"])]
    sp_coefs = []
    for name, m in models.items():
        par = "rho" if "lag" in name else "lambda"
        terms = ["Intercept"] + PREDICTORS + [par]
        betas = np.asarray(m.betas).ravel()
        for t, b, z in zip(terms, betas, m.z_stat):
            sp_coefs.append(dict(model=name, term=t, coef=float(b), z=float(z[0]), p=float(z[1])))
        mm = moran(m.e_filtered if "error" in name else m.u, w)     # error model: spatially filtered residuals
        summary.append(dict(model=name, spatial_param=float(betas[-1]), loglik=float(m.logll), aic=float(m.aic),
                            resid_moran_I=mm["I"], resid_moran_p=mm["p"]))
    pd.DataFrame(summary).to_csv(TAB / "spatial_models.csv", index=False)
    pd.DataFrame(sp_coefs).to_csv(TAB / "spatial_model_coefs.csv", index=False)
    results["spatial_models"] = summary
    print("\n== Spatial lag / error ==")
    print(pd.DataFrame(summary).round(4).to_string(index=False))

    # -------------------------------- random forest vs OLS, spatial block CV
    Xd, y1 = design(dom), dom[Y].to_numpy()
    blocks = (dom["ix"] // 6).astype(int) * 10000 + (dom["iy"] // 6).astype(int)      # 3 km blocks
    spatial_folds = list(GroupKFold(n_splits=5).split(Xd, groups=blocks))
    oof_ols, oof_rf, oof_rf_random = np.zeros(len(dom)), np.zeros(len(dom)), np.zeros(len(dom))
    imp = []
    for tr, te in spatial_folds:
        A = np.column_stack([np.ones(len(tr)), Xd.iloc[tr]])
        beta = np.linalg.lstsq(A, y1[tr], rcond=None)[0]
        oof_ols[te] = np.column_stack([np.ones(len(te)), Xd.iloc[te]]) @ beta
        rf = make_rf().fit(Xd.iloc[tr], y1[tr])
        oof_rf[te] = rf.predict(Xd.iloc[te])
        pi = permutation_importance(rf, Xd.iloc[te], y1[te], n_repeats=5, random_state=0, n_jobs=-1)
        imp.append(pi.importances_mean)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Xd):       # ordinary CV, for contrast
        oof_rf_random[te] = make_rf().fit(Xd.iloc[tr], y1[tr]).predict(Xd.iloc[te])

    cv = pd.DataFrame([
        dict(model="OLS", cv="spatial blocks (3 km)", r2=r2(y1, oof_ols), rmse=rmse(y1, oof_ols),
             resid_moran_I=moran(y1 - oof_ols, w)["I"]),
        dict(model="Random forest", cv="spatial blocks (3 km)", r2=r2(y1, oof_rf), rmse=rmse(y1, oof_rf),
             resid_moran_I=moran(y1 - oof_rf, w)["I"]),
        dict(model="Random forest", cv="random folds (optimistic)", r2=r2(y1, oof_rf_random),
             rmse=rmse(y1, oof_rf_random), resid_moran_I=moran(y1 - oof_rf_random, w)["I"])])
    cv.to_csv(TAB / "model_cv.csv", index=False)
    importance = pd.DataFrame({"variable": PREDICTORS, "label": [LABEL[c] for c in PREDICTORS],
                               "perm_importance_r2_drop": np.mean(imp, axis=0)}).sort_values(
        "perm_importance_r2_drop", ascending=False)
    importance.to_csv(TAB / "rf_importance.csv", index=False)
    results["cv"] = cv.to_dict("records")
    results["rf_importance"] = importance.to_dict("records")
    print("\n== Cross-validated accuracy ==")
    print(cv.round(4).to_string(index=False))
    print(importance.round(4).to_string(index=False))

    # ------------------------------------------------------------- sensitivity
    domains = {"all cells (incl. hills)": cells, "primary: slope <= 10 deg": cells[cells["SLOPE"] <= 10],
               "strict: slope <= 5 deg": cells[cells["SLOPE"] <= 5]}
    specs = {"main": PREDICTORS, "no terrain terms": ["NDVI", "BUILT_FRAC", "MNDWI"],
             "no MNDWI": ["NDVI", "BUILT_FRAC", "ELEV", "SLOPE"],
             "built-up only (+terrain)": ["BUILT_FRAC", "ELEV", "SLOPE"],
             "NDBI instead of NDVI": ["NDBI", "BUILT_FRAC", "MNDWI", "ELEV", "SLOPE"]}
    rows = []
    for dname, d in domains.items():
        d = d.reset_index(drop=True)
        wd = knn_weights(d)
        for sname, cols in specs.items():
            m, _ = fit_ols(d, cols)
            row = dict(domain=dname, spec=sname, n=len(d), r2=m.rsquared, adj_r2=m.rsquared_adj,
                       resid_moran_I=moran(m.resid, wd)["I"])
            for c in ("NDVI", "NDBI", "BUILT_FRAC", "MNDWI", "ELEV", "SLOPE"):
                row[f"b_{c}"] = float(m.params.get(c, np.nan))
            rows.append(row)
    sens = pd.DataFrame(rows)
    sens.to_csv(TAB / "sensitivity.csv", index=False)
    results["sensitivity"] = rows
    print("\n== Sensitivity (coefficients are per +0.1 NDVI/NDBI/MNDWI/built, per +100 m, per +1 deg) ==")
    print(sens.round(3).to_string(index=False))

    # ------------------------------------- LST by dominant land cover (cells >= 50% one class)
    lc = {"Built-up": "BUILT_FRAC", "Bare / sparse": "BARE_FRAC", "Cropland": "CROP_FRAC",
          "Trees": "TREE_FRAC", "Grass / shrub": "GRASS_SHRUB_FRAC"}
    fr = dom[list(lc.values())].to_numpy()
    dominant, share = fr.argmax(axis=1), fr.max(axis=1)
    rows = []
    for j, (name, col) in enumerate(lc.items()):
        m = (dominant == j) & (share >= 0.5)
        rows.append(dict(land_cover=name, n_cells=int(m.sum()), lst_mean=float(dom.loc[m, Y].mean()),
                         lst_sd=float(dom.loc[m, Y].std()), ndvi_mean=float(dom.loc[m, "NDVI"].mean()),
                         elev_mean=float(dom.loc[m, "ELEV"].mean())))
    lc_tab = pd.DataFrame(rows)
    lc_tab.to_csv(TAB / "lst_by_land_cover.csv", index=False)
    results["lst_by_land_cover"] = rows
    print("\n== Mean LST by dominant land cover (primary domain) ==")
    print(lc_tab.round(2).to_string(index=False))

    # Differences in mean LST with 95% CIs from a block bootstrap (3 km blocks), because neighbouring
    # cells are strongly autocorrelated and a plain t-test would be far too confident.
    cls = np.where(share >= 0.5, dominant, -1)                 # -1 = mixed cell
    blk = blocks.to_numpy()
    ublk = np.unique(blk)
    where_block = {b: np.where(blk == b)[0] for b in ublk}
    contrasts = {"Built-up - Cropland": ([0], [2]), "Built-up - Bare / sparse": ([0], [1]),
                 "Built-up - Trees": ([0], [3]), "Built-up - Grass / shrub": ([0], [4]),
                 "Built-up - open dry land (crop+bare+grass)": ([0], [1, 2, 4])}
    rng = np.random.default_rng(0)
    draws = {k: [] for k in contrasts}
    for _ in range(2000):
        ids = np.concatenate([where_block[b] for b in rng.choice(ublk, len(ublk))])
        c, yy = cls[ids], y1[ids]
        for name, (a, b) in contrasts.items():
            ma, mb = np.isin(c, a), np.isin(c, b)
            if ma.any() and mb.any():
                draws[name].append(yy[ma].mean() - yy[mb].mean())
    crow = []
    for name, (a, b) in contrasts.items():
        est = y1[np.isin(cls, a)].mean() - y1[np.isin(cls, b)].mean()
        lo, hi = np.percentile(draws[name], [2.5, 97.5])
        crow.append(dict(contrast=name, diff_deg_c=float(est), ci_low=float(lo), ci_high=float(hi)))
    pd.DataFrame(crow).to_csv(TAB / "lst_contrasts.csv", index=False)
    results["lst_contrasts"] = crow
    print("\n== LST contrasts, block-bootstrap 95% CI ==")
    print(pd.DataFrame(crow).round(2).to_string(index=False))

    # ------------------------------------------------------- per-cell results
    out = dom[["cell_id", "ix", "iy", "x_c", "y_c", Y]].copy()
    out["fitted_ols"], out["resid_ols"] = ols.fittedvalues.values, ols.resid.values
    out["oof_ols"], out["oof_rf"] = oof_ols, oof_rf
    out["resid_cv_ols"], out["resid_cv_rf"] = y1 - oof_ols, y1 - oof_rf
    out.to_csv(TAB / "cell_results.csv", index=False)
    save_json(results, "results_models.json")
    print("\nSaved tables to", TAB)


if __name__ == "__main__":
    main()
