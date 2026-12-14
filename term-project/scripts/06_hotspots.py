"""Hot spots (Getis-Ord Gi*) and clusters/outliers (Anselin Local Moran's I) of LST.

Equivalent ArcGIS Pro tools: Hot Spot Analysis (Getis-Ord Gi*) and Cluster and Outlier Analysis
(Anselin Local Moran's I), both with FDR correction. Neighbourhood: 8 nearest cells (about 1.5 km).

Outputs (outputs/tables): hotspots.csv, hotspot_profile.csv, results_hotspots.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TAB, Y, fdr, knn_weights, load_cells, save_json  # noqa: E402

import esda  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from esda.getisord import G_Local  # noqa: E402
from scipy.stats import norm  # noqa: E402


def main():
    cells = load_cells()
    dom = cells[cells["primary"]].reset_index(drop=True)
    w = knn_weights(dom)
    y = dom[Y].to_numpy()

    # ---- Getis-Ord Gi* (focal cell included), FDR-adjusted
    # Binary weights: with row-standardised weights the library's star option mis-scales the z-scores
    # (checked against the Ord & Getis formula), so Gi* uses 0/1 weights, as ArcGIS does. Analytic z-scores only.
    w_bin = knn_weights(dom)
    w_bin.transform = "B"
    gi = G_Local(y, w_bin, transform="B", star=True, permutations=0)
    z = np.asarray(gi.Zs)
    p = 2 * norm.sf(np.abs(z))
    _, q = fdr(p)
    conf = np.select([q <= 0.01, q <= 0.05, q <= 0.10], [3, 2, 1], default=0)
    gi_bin = np.where(z > 0, conf, -conf)                  # +3 = hot at 99%, -3 = cold at 99%, 0 = not significant

    # ---- Anselin Local Moran's I (HH, LL, HL, LH), FDR-adjusted pseudo p-values
    lisa = esda.Moran_Local(y, w, transformation="r", permutations=999, seed=0)
    reject, q_lisa = fdr(lisa.p_sim, alpha=0.05)
    names = {1: "HH (hot cluster)", 2: "LH (cool outlier in hot area)", 3: "LL (cold cluster)", 4: "HL (hot outlier in cool area)"}
    cluster = np.where(reject, [names[int(v)] for v in lisa.q], "Not significant")

    out = dom[["cell_id", "ix", "iy", "x_c", "y_c", Y]].copy()
    out["gi_z"], out["gi_q"], out["gi_bin"] = z, q, gi_bin
    out["lisa_I"], out["lisa_q"], out["lisa_cluster"] = lisa.Is, q_lisa, cluster
    out.to_csv(TAB / "hotspots.csv", index=False)

    # ---- what are the hot and cold spots made of?
    prof = dom.assign(gi_bin=gi_bin)
    prof["group"] = np.select([prof["gi_bin"] >= 2, prof["gi_bin"] <= -2], ["Hot spot (95%+)", "Cold spot (95%+)"],
                              default="Not significant / 90%")
    profile = prof.groupby("group").agg(n_cells=(Y, "size"), lst_mean=(Y, "mean"), ndvi=("NDVI", "mean"),
                                        built=("BUILT_FRAC", "mean"), crop=("CROP_FRAC", "mean"),
                                        bare=("BARE_FRAC", "mean"), trees=("TREE_FRAC", "mean"),
                                        elev=("ELEV", "mean")).reset_index()
    profile.to_csv(TAB / "hotspot_profile.csv", index=False)

    counts_gi = pd.Series(gi_bin).value_counts().sort_index().to_dict()
    counts_lisa = pd.Series(cluster).value_counts().to_dict()
    save_json(dict(n=len(dom), gi_bin_counts={int(k): int(v) for k, v in counts_gi.items()},
                   lisa_counts=counts_lisa, global_gi_z_range=[float(z.min()), float(z.max())],
                   profile=profile.to_dict("records")), "results_hotspots.json")

    print("Gi* bins (+3/+2/+1 hot at 99/95/90% after FDR, negative = cold):", counts_gi)
    print("LISA clusters:", counts_lisa)
    print(profile.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
