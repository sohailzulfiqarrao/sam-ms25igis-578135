"""Geographically weighted regression (GWR) on the 500 m grid.

Equivalent ArcGIS Pro tool: Geographically Weighted Regression (GWR) - adaptive neighbours,
bisquare kernel, bandwidth chosen by AICc.

Outputs (outputs/tables): gwr_local.csv, gwr_coef_summary.csv, gwr_cv.csv, results_gwr.json
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL, PREDICTORS, TAB, Y, design, knn_weights, load_cells, save_json  # noqa: E402

import esda  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mgwr.gwr import GWR  # noqa: E402
from mgwr.sel_bw import Sel_BW  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402


def moran(values, w, seed=0):
    np.random.seed(seed)
    m = esda.Moran(np.asarray(values, float).ravel(), w, permutations=999)
    return dict(I=float(m.I), z=float(m.z_sim), p=float(m.p_sim))


def main():
    t0 = time.time()
    cells = load_cells()
    dom = cells[cells["primary"]].reset_index(drop=True)
    coords = dom[["x_c", "y_c"]].to_numpy()
    y, X = dom[[Y]].to_numpy(), design(dom).to_numpy()
    n = len(dom)
    terms = ["Intercept"] + PREDICTORS
    print(f"GWR on {n} cells, {len(PREDICTORS)} predictors", flush=True)

    bw = int(Sel_BW(coords, y, X, kernel="bisquare", fixed=False, constant=True).search(criterion="AICc"))
    print(f"AICc bandwidth: {bw} nearest neighbours ({bw / n:.1%} of cells) [{time.time() - t0:.0f} s]", flush=True)

    res = GWR(coords, y, X, bw, kernel="bisquare", fixed=False, constant=True).fit()
    ols = GWR(coords, y, X, 1e9, kernel="gaussian", fixed=True, constant=True).fit()   # OLS via the same code
    tf = res.filter_tvals()
    crit = float(res.critical_tval())
    print(f"GWR  R2 {res.R2:.4f} adjR2 {res.adj_R2:.4f} AICc {res.aicc:.1f} ENP {res.ENP:.1f} | "
          f"OLS-equivalent R2 {ols.R2:.4f} AICc {ols.aicc:.1f} | critical t {crit:.2f}", flush=True)

    w = knn_weights(dom)
    mor = moran(res.resid_response, w)
    print(f"Moran's I of GWR residuals: {mor['I']:.3f} (p={mor['p']:.3f})", flush=True)

    # coefficient summary (per one STEP of each predictor)
    rows = []
    for j, term in enumerate(terms):
        b = res.params[:, j]
        rows.append(dict(term=term, label="Intercept" if j == 0 else LABEL[term],
                         ols=float(ols.params[:, j].mean()), min=b.min(), q25=np.percentile(b, 25),
                         median=np.median(b), mean=b.mean(), q75=np.percentile(b, 75), max=b.max(),
                         pct_significant=float((tf[:, j] != 0).mean()),
                         pct_sig_negative=float((tf[:, j] < 0).mean()), pct_sig_positive=float((tf[:, j] > 0).mean())))
    coef_summary = pd.DataFrame(rows)
    coef_summary.to_csv(TAB / "gwr_coef_summary.csv", index=False)
    print(coef_summary.round(3).to_string(index=False), flush=True)

    local = dom[["cell_id", "ix", "iy", "x_c", "y_c", Y]].copy()
    for j, term in enumerate(terms):
        local[f"b_{term}"] = res.params[:, j]
        local[f"t_{term}"] = tf[:, j]                      # 0 where not significant after the alpha adjustment
    local["local_r2"] = np.asarray(res.localR2).ravel()
    local["fitted_gwr"] = np.asarray(res.predy).ravel()
    local["resid_gwr"] = np.asarray(res.resid_response).ravel()
    local.to_csv(TAB / "gwr_local.csv", index=False)          # saved now; rewritten with CV columns below
    results = dict(n=n, bandwidth_neighbours=bw, bandwidth_share=bw / n, r2=res.R2, adj_r2=res.adj_R2,
                   aicc=res.aicc, enp=res.ENP, sigma2=res.sigma2, critical_t=crit,
                   ols_equivalent=dict(r2=ols.R2, aicc=ols.aicc), moran_resid=mor)
    save_json(results, "results_gwr.json")

    # ---- spatial block cross-validation (same 3 km blocks and folds as the OLS / forest comparison)
    blocks = (dom["ix"] // 6).astype(int) * 10000 + (dom["iy"] // 6).astype(int)
    oof = np.zeros(n)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, groups=blocks), 1):
        model = GWR(coords[tr], y[tr], X[tr], bw, kernel="bisquare", fixed=False, constant=True)
        out = model.predict(coords[te], X[te], exog_scale=1.0, exog_resid=np.zeros((len(tr), 1)))
        oof[te] = out.predictions.ravel()
        print(f"  CV fold {k} done [{time.time() - t0:.0f} s]", flush=True)
    yy = y.ravel()
    cv = dict(model="GWR", cv="spatial blocks (3 km)", r2=float(1 - np.sum((yy - oof) ** 2) / np.sum((yy - yy.mean()) ** 2)),
              rmse=float(np.sqrt(np.mean((yy - oof) ** 2))), resid_moran_I=moran(yy - oof, w)["I"])
    pd.DataFrame([cv]).to_csv(TAB / "gwr_cv.csv", index=False)
    local["oof_gwr"], local["resid_cv_gwr"] = oof, yy - oof
    local.to_csv(TAB / "gwr_local.csv", index=False)
    print("GWR spatial-CV:", cv, flush=True)

    results.update(cv=cv, runtime_s=time.time() - t0)
    save_json(results, "results_gwr.json")
    print(f"Core results saved [{time.time() - t0:.0f} s]; running local collinearity (slow, optional) ...", flush=True)

    # local multicollinearity, last because it is slow (returns correlations, VIFs, condition numbers, VDPs)
    try:
        _, lvif, lcn, _ = res.local_collinearity()
        lcn = np.asarray(lcn).ravel()
        results["collinearity"] = dict(
            max_condition_number=float(lcn.max()), share_cn_over_30=float((lcn > 30).mean()),
            max_local_vif={p: float(lvif[:, j].max()) for j, p in enumerate(PREDICTORS)},
            share_vif_over_7_5={p: float((lvif[:, j] > 7.5).mean()) for j, p in enumerate(PREDICTORS)})
        print("Local collinearity:", results["collinearity"], flush=True)
        save_json(results, "results_gwr.json")
    except Exception as exc:                                  # diagnostic only; never block the main results
        print("Local collinearity skipped:", exc, flush=True)
    print(f"Done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
