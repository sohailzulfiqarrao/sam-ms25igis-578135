"""Figures for the report, from the tables written by scripts 03-06.

Outputs (outputs/figures): 01_lst_map, 02_hotspots_gi, 03_lisa_clusters, 04_gwr_coefficients,
05_residual_maps, 06_model_comparison, 07_land_cover_lst, 08_ndvi_vs_lst (PNG)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CELL, FIG, LABEL, PREDICTORS, TAB, Y, Canvas, load_cells  # noqa: E402

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import matplotlib.patheffects as pe  # noqa: E402
from pyproj import Transformer  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.dpi": 100})
STEEP, INSIG = "#b3b3b3", "#e8e8e8"
SUBTITLE = "500 m cells | Landsat 8/9 mean of 6 dates, May-June 2026 | steep cells (slope > 10 deg) excluded (grey) | landmarks approximate"
# Approximate landmark positions (lon, lat), for orientation only
LANDMARKS = {"Blue Area (Islamabad)": (73.0560, 33.7100), "Saddar (Rawalpindi)": (73.0470, 33.5973),
             "Rawal Lake": (73.1250, 33.7050), "Chaklala": (73.0990, 33.5617)}
_to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)


def base_map(ax, canvas, steep_mask_arr, landmarks=False):
    ax.imshow(steep_mask_arr, extent=canvas.extent, cmap=ListedColormap([STEEP]), interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    if landmarks:
        for name, (lon, lat) in LANDMARKS.items():
            x, y = _to_utm.transform(lon, lat)
            ax.plot(x, y, marker="*", color="black", markersize=9, markeredgecolor="white", zorder=5)
            ax.text(x + 300, y + 300, name, fontsize=7.5, zorder=5,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    x0, x1, y0, _ = canvas.extent                        # 5 km scale bar
    ax.plot([x0 + 1000, x0 + 6000], [y0 + 1200, y0 + 1200], color="black", lw=3)
    ax.text(x0 + 3500, y0 + 1700, "5 km", ha="center", fontsize=8)


def draw_workflow(n_cells):
    from matplotlib.patches import FancyBboxPatch
    stages = [
        ("1  Open data", ["Landsat 8/9 Collection 2 Level-2", "6 clear dates, May-June 2026",
                          "Copernicus DEM GLO-30", "ESA WorldCover 2021 (10 m)"], "#dbe9f6"),
        ("2  Pre-processing", ["Cloud, shadow, uncertainty masks", "LST (deg C), NDVI, NDBI, MNDWI",
                               "6-date mean composite", "Slope, land-cover fractions"], "#e2f0d9"),
        ("3  500 m grid", ["Zonal means per cell", "Coverage, LST and water filters",
                           "Primary domain: slope <= 10 deg", f"n = {n_cells:,} cells"], "#fff2cc"),
        ("4  Modelling", ["OLS + spatial diagnostics", "Spatial lag / error (ML)",
                          "GWR (adaptive bisquare, AICc)", "Random forest, spatial-block CV"], "#fce4d6"),
        ("5  Patterns and checks", ["Gi* hot spots, local Moran", "Land-cover contrasts (bootstrap)",
                                    "Sensitivity: domain, specification"], "#e4dfec"),
    ]
    fig, ax = plt.subplots(figsize=(15, 3.4))
    ax.set_xlim(0, 15.3), ax.set_ylim(0, 3.4), ax.axis("off")
    w, gap = 2.7, 0.4
    for i, (head, lines, col) in enumerate(stages):
        x = 0.1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.15), w, 3.05, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=col, ec="#555555", lw=1))
        ax.text(x + w / 2, 2.85, head, ha="center", va="center", fontsize=11, fontweight="bold")
        for j, t in enumerate(lines):
            ax.text(x + 0.12, 2.2 - j * 0.55, t, ha="left", va="center", fontsize=8.3)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + w + gap - 0.03, 1.7), xytext=(x + w + 0.03, 1.7),
                        arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#333333"))
    fig.savefig(FIG / "09_workflow.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    cells = load_cells()
    canvas = Canvas(cells)
    draw_workflow(int(cells["primary"].sum()))
    steep = cells[~cells["primary"]]
    steep_arr = canvas.paint(steep, np.ones(len(steep)))
    dom = cells[cells["primary"]]
    ols = pd.read_csv(TAB / "cell_results.csv")

    def show_map(ax, sub, values, title, landmarks=False, **kw):
        base_map(ax, canvas, steep_arr, landmarks)
        im = ax.imshow(canvas.paint(sub, values), extent=canvas.extent, interpolation="nearest", **kw)
        ax.set_title(title)
        return im

    # ---- 01 LST map
    fig, ax = plt.subplots(figsize=(8.5, 9))
    im = show_map(ax, dom, dom[Y], "Islamabad-Rawalpindi: mean daytime land surface temperature",
                  landmarks=True, cmap="RdYlBu_r")
    fig.colorbar(im, ax=ax, shrink=0.7, label="deg C")
    ax.set_xlabel(SUBTITLE, fontsize=7)
    fig.savefig(FIG / "01_lst_map.png", dpi=140, bbox_inches="tight"), plt.close(fig)

    # ---- 02 Gi* hot spots and 03 LISA clusters
    hs_path = TAB / "hotspots.csv"
    if hs_path.exists():
        hs = pd.read_csv(hs_path)
        sub = dom.set_index("cell_id").loc[hs["cell_id"]].reset_index()
        colors = ["#2166ac", "#67a9cf", "#d1e5f0", "#f0f0f0", "#fddbc7", "#ef8a62", "#b2182b"]
        fig, ax = plt.subplots(figsize=(8.5, 9))
        base_map(ax, canvas, steep_arr, landmarks=True)
        ax.imshow(canvas.paint(sub, hs["gi_bin"] + 3), extent=canvas.extent, interpolation="nearest",
                  cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(-0.5, 7.5), 7))
        labels = ["Cold spot 99%", "Cold spot 95%", "Cold spot 90%", "Not significant",
                  "Hot spot 90%", "Hot spot 95%", "Hot spot 99%"]
        ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)], loc="upper right",
                  fontsize=8, framealpha=0.9)
        ax.set_title("Getis-Ord Gi* hot spots of LST (FDR-corrected, 8-neighbour)")
        ax.set_xlabel(SUBTITLE, fontsize=7)
        fig.savefig(FIG / "02_hotspots_gi.png", dpi=140, bbox_inches="tight"), plt.close(fig)

        cats = ["HH (hot cluster)", "HL (hot outlier in cool area)", "LH (cool outlier in hot area)",
                "LL (cold cluster)", "Not significant"]
        cols = ["#b2182b", "#fdae61", "#92c5de", "#2166ac", "#f0f0f0"]
        code = hs["lisa_cluster"].map({c: i for i, c in enumerate(cats)}).to_numpy()
        fig, ax = plt.subplots(figsize=(8.5, 9))
        base_map(ax, canvas, steep_arr, landmarks=True)
        ax.imshow(canvas.paint(sub, code), extent=canvas.extent, interpolation="nearest",
                  cmap=ListedColormap(cols), norm=BoundaryNorm(np.arange(-0.5, 5.5), 5))
        ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(cols, cats)], loc="upper right",
                  fontsize=8, framealpha=0.9)
        ax.set_title("Anselin Local Moran's I cluster and outlier map of LST (FDR-corrected)")
        ax.set_xlabel(SUBTITLE, fontsize=7)
        fig.savefig(FIG / "03_lisa_clusters.png", dpi=140, bbox_inches="tight"), plt.close(fig)

    # ---- 04 GWR local coefficients, 05 residual maps
    gw_path = TAB / "gwr_local.csv"
    if gw_path.exists():
        gw = pd.read_csv(gw_path)
        sub = dom.set_index("cell_id").loc[gw["cell_id"]].reset_index()
        all_panels = [("NDVI", "NDVI (+0.1)"), ("BUILT_FRAC", "Built-up fraction (+0.1)"), ("MNDWI", "MNDWI (+0.1)"),
                      ("ELEV", "Elevation (+100 m)"), ("SLOPE", "Slope (+1 deg)"), ("local_r2", "Local R2")]
        key_panels = [("NDVI", "NDVI (+0.1)"), ("MNDWI", "MNDWI (+0.1)"),
                      ("BUILT_FRAC", "Built-up fraction (+0.1): mostly not significant"), ("local_r2", "Local R2")]
        for panels, nr, nc, size, name in ((all_panels, 2, 3, (16, 11), "04_gwr_coefficients.png"),
                                           (key_panels, 2, 2, (11.5, 10.8), "04b_gwr_key_effects.png")):
            fig, axes = plt.subplots(nr, nc, figsize=size)
            for ax, (key, title) in zip(axes.ravel(), panels):
                base_map(ax, canvas, steep_arr)
                if key == "local_r2":
                    im = show_map(ax, sub, gw["local_r2"], title, cmap="viridis", vmin=0.5, vmax=1)
                else:
                    b, t = gw[f"b_{key}"].to_numpy(), gw[f"t_{key}"].to_numpy()
                    ax.imshow(canvas.paint(sub, np.ones(len(sub))), extent=canvas.extent,
                              cmap=ListedColormap([INSIG]), interpolation="nearest")
                    lim = np.percentile(np.abs(b[t != 0]), 98) if (t != 0).any() else 1
                    im = ax.imshow(canvas.paint(sub, np.where(t != 0, b, np.nan)), extent=canvas.extent,
                                   interpolation="nearest", cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim))
                    ax.set_title(f"GWR local effect: {title}")
                fig.colorbar(im, ax=ax, shrink=0.7)
            fig.suptitle("GWR (adaptive bisquare, AICc bandwidth): deg C per step; light grey = not significant; "
                         "dark grey = excluded steep cells", fontsize=12)
            fig.tight_layout()
            fig.savefig(FIG / name, dpi=130), plt.close(fig)

        res = ols.set_index("cell_id")
        panels = [("OLS residuals (in-sample)", res.loc[sub["cell_id"], "resid_ols"].to_numpy()),
                  ("GWR residuals (in-sample)", gw["resid_gwr"].to_numpy()),
                  ("GWR residuals (spatial-block CV)", gw["resid_cv_gwr"].to_numpy())]
        fig, axes = plt.subplots(1, 3, figsize=(17, 6.5))
        for ax, (title, v) in zip(axes, panels):
            im = show_map(ax, sub, v, title, cmap="RdBu_r", norm=TwoSlopeNorm(0, -3, 3))
        fig.colorbar(im, ax=axes, shrink=0.7, label="observed - predicted LST (deg C)")
        fig.savefig(FIG / "05_residual_maps.png", dpi=130, bbox_inches="tight"), plt.close(fig)

    # ---- 06 model comparison
    cv = pd.read_csv(TAB / "model_cv.csv")
    if (TAB / "gwr_cv.csv").exists():
        cv = pd.concat([cv, pd.read_csv(TAB / "gwr_cv.csv")], ignore_index=True)
    imp = pd.read_csv(TAB / "rf_importance.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    names = [f"{m}\n{c.split(' (')[0]}" for m, c in zip(cv["model"], cv["cv"])]
    bars = a1.bar(names, cv["r2"], color=["#4c72b0", "#55a868", "#c0c0c0", "#dd8452"][:len(cv)])
    for b, v, r in zip(bars, cv["r2"], cv["rmse"]):
        a1.text(b.get_x() + b.get_width() / 2, v + 0.005, f"R2 {v:.3f}\nRMSE {r:.2f}", ha="center", fontsize=8)
    a1.set_ylim(min(0.6, cv["r2"].min() - 0.05), 1.0)
    a1.set_ylabel("Out-of-sample R2")
    a1.set_title("Predictive accuracy on held-out 3 km blocks")
    share = imp["perm_importance_r2_drop"].clip(lower=0)
    a2.barh(imp["label"][::-1], (100 * share / share.sum())[::-1], color="#55a868")
    a2.set_xlabel("Share of total permutation importance (%)")
    a2.set_title("Random forest: what drives LST")
    fig.tight_layout()
    fig.savefig(FIG / "06_model_comparison.png", dpi=140), plt.close(fig)

    # ---- 07 land cover and contrasts
    lc = pd.read_csv(TAB / "lst_by_land_cover.csv")
    ct = pd.read_csv(TAB / "lst_contrasts.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    order = lc.sort_values("lst_mean")
    a1.barh(order["land_cover"], order["lst_mean"], xerr=order["lst_sd"], color="#dd8452", capsize=3)
    for y_, (m, n) in enumerate(zip(order["lst_mean"], order["n_cells"])):
        a1.text(m + 0.1, y_ - 0.32, f"{m:.1f} (n={n})", fontsize=8)
    a1.set_xlim(34, 46)
    a1.set_xlabel("Mean LST, deg C (bars = 1 SD across cells)")
    a1.set_title("LST by dominant land cover (cells >= 50% one class)")
    yy = np.arange(len(ct))[::-1]
    a2.errorbar(ct["diff_deg_c"], yy, xerr=[ct["diff_deg_c"] - ct["ci_low"], ct["ci_high"] - ct["diff_deg_c"]],
                fmt="o", color="#4c72b0", capsize=4)
    a2.axvline(0, color="black", lw=0.8)
    a2.set_yticks(yy, ct["contrast"], fontsize=8)
    a2.set_xlabel("Difference in mean LST, deg C (95% block-bootstrap CI)")
    a2.set_title("Is built-up land hotter than its surroundings?")
    fig.tight_layout()
    fig.savefig(FIG / "07_land_cover_lst.png", dpi=140), plt.close(fig)

    # ---- 08 NDVI vs LST
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    hb = ax.hexbin(dom["NDVI"], dom[Y], gridsize=45, cmap="viridis", mincnt=1, bins="log")
    k, c = np.polyfit(dom["NDVI"], dom[Y], 1)
    xs = np.array([dom["NDVI"].min(), dom["NDVI"].max()])
    ax.plot(xs, k * xs + c, color="red", lw=1.5, label=f"slope {k / 10:.2f} deg C per +0.1 NDVI")
    ax.set_xlabel("NDVI (500 m mean)"), ax.set_ylabel("LST (deg C)")
    ax.legend(), fig.colorbar(hb, label="cells (log)")
    fig.tight_layout()
    fig.savefig(FIG / "08_ndvi_vs_lst.png", dpi=140), plt.close(fig)
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()
