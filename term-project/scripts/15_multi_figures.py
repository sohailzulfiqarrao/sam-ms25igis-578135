"""Figures and summary numbers for the seasonal and multi-year analysis (reads outputs/tables/multi).

Outputs (outputs/figures): 13_seasonal.png, 14_multiyear.png, 15_persistence.png, 16_modis.png
        (outputs/tables/multi): persistence_summary.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from common import FIG, TAB, Canvas, load_cells  # noqa: E402

OUT = TAB / "multi"
SEASONS = ["winter", "spring", "pre-monsoon", "monsoon", "post-monsoon"]
LCOL = {"Built-up": "#d7191c", "Cropland": "#c51b8a", "Trees": "#1a9850", "Bare / sparse": "#8c8c8c", "Grass / shrub": "#a6a62a"}


def load(name):
    df = pd.read_csv(OUT / name)
    if "composite" in df:
        parts = df["composite"].str.split("_", n=1, expand=True)
        df["year"], df["season"] = parts[0].astype(int), parts[1]
    return df


def seasonal_figure(S, C, LCm):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    x = np.arange(len(SEASONS))
    ax = axes[0, 0]
    for name, col in LCOL.items():
        for yr, ls in ((2025, "-"), (2024, "--")):
            d = LCm[(LCm["year"] == yr) & (LCm["land_cover"] == name)].set_index("season").reindex(SEASONS)
            ax.plot(x, d["lst_mean"], ls, color=col, marker="o", ms=4, label=name if yr == 2025 else None)
    ax.set_title("(a) Mean LST by dominant land cover\n(solid 2025, dashed 2024)", fontsize=10)
    ax.set_ylabel("LST (°C)")
    ax.legend(fontsize=8, ncol=2)

    def forest(ax, df, col_b, col_lo=None, col_hi=None, se=None, title="", ylabel=""):
        ax.axhline(0, color="black", lw=0.8)
        for yr, off, fill in ((2025, -0.08, True), (2024, 0.08, False)):
            d = df[df["year"] == yr].set_index("season").reindex(SEASONS)
            if se is not None:
                y, lo, hi = d[col_b], d[col_b] - 1.96 * d[se], d[col_b] + 1.96 * d[se]
            else:
                y, lo, hi = d[col_b], d[col_lo], d[col_hi]
            ax.errorbar(x + off, y, yerr=[(y - lo).to_numpy(), (hi - y).to_numpy()], fmt="o", capsize=3, ms=6,
                        mfc="#2c7bb6" if fill else "white", mec="#2c7bb6", color="#2c7bb6", label=str(yr))
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)

    cc = C[C["contrast"] == "Built-up - Cropland"]
    forest(axes[0, 1], cc, "diff", "ci_low", "ci_high", title="(b) Built-up minus cropland LST\n(95% block-bootstrap CI)", ylabel="°C")
    forest(axes[1, 0], S, "err_b_NDVI", se="err_se_NDVI", title="(c) NDVI effect (spatial error model, 95% CI)", ylabel="°C per +0.1 NDVI")
    forest(axes[1, 1], S, "err_b_BUILT_FRAC", se="err_se_BUILT_FRAC", title="(d) Built-up fraction effect (spatial error model, 95% CI)",
           ylabel="°C per +0.1 built-up fraction")
    for ax in axes.ravel():
        ax.set_xticks(x, SEASONS, rotation=20, fontsize=9)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "13_seasonal.png", dpi=140)
    plt.close(fig)


def multiyear_figure(S, C):
    pm = S[S["season"] == "pre-monsoon"].sort_values("year")
    cc = C[(C["contrast"] == "Built-up - Cropland") & (C["season"] == "pre-monsoon")].sort_values("year")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    ax.axhline(0, color="black", lw=0.8)
    ax.errorbar(pm["year"], pm["err_b_NDVI"], yerr=1.96 * pm["err_se_NDVI"], fmt="o-", capsize=3, color="#1a9850")
    ax.set_title("(a) NDVI effect (spatial error model, 95% CI)", fontsize=10)
    ax.set_ylabel("°C per +0.1 NDVI")
    ax = axes[1]
    ax.axhline(0, color="black", lw=0.8)
    ax.errorbar(cc["year"], cc["diff"], yerr=[cc["diff"] - cc["ci_low"], cc["ci_high"] - cc["diff"]], fmt="o-", capsize=3, color="#d7191c")
    ax.set_title("(b) Built-up minus cropland LST (95% CI)", fontsize=10)
    ax.set_ylabel("°C")
    ax = axes[2]
    for k, lab, col in (("cv_r2_gwr", "GWR", "#ff7f0e"), ("cv_r2_rf", "Random forest", "#2ca02c"), ("cv_r2_ols", "OLS", "#1f77b4")):
        ax.plot(pm["year"], pm[k], "o-", label=lab, color=col)
    ax.set_title("(c) Out-of-sample R² (3 km blocks)", fontsize=10)
    ax.set_ylabel("R²")
    ax.legend(fontsize=8)
    for ax, n_ in zip(axes, range(3)):
        ax.set_xticks(pm["year"], [f"{y}\n(n={int(n)})" for y, n in zip(pm["year"], pm["n_dates"])], fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "14_multiyear.png", dpi=140)
    plt.close(fig)


def persistence_figure(G):
    pm = G[G["season"] == "pre-monsoon"]
    years = sorted(pm["year"].unique())
    agg = pm.groupby(["ix", "iy"]).agg(n=("hot", "size"), hot=("hot", "sum"), cold=("cold", "sum")).reset_index()
    agg = agg[agg["n"] >= 3]
    agg["hot_share"], agg["cold_share"] = agg["hot"] / agg["n"], agg["cold"] / agg["n"]
    cells = load_cells()
    canvas = Canvas(cells)
    steep = cells[~cells["primary"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    for ax, col, cmap, title in ((axes[0], "hot_share", "Reds", "(a) Share of pre-monsoon years a cell is a hot spot"),
                                 (axes[1], "cold_share", "Blues", "(b) Share of pre-monsoon years a cell is a cold spot")):
        ax.imshow(canvas.paint(steep, np.ones(len(steep))), extent=canvas.extent, cmap=ListedColormap(["#b3b3b3"]), interpolation="nearest")
        im = ax.imshow(canvas.paint(agg, agg[col]), extent=canvas.extent, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
        x0, _, y0, _ = canvas.extent
        ax.plot([x0 + 1000, x0 + 6000], [y0 + 1200, y0 + 1200], "k-", lw=3)
        ax.text(x0 + 3500, y0 + 1700, "5 km", ha="center", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle(f"Persistence of Gi* hot and cold spots, pre-monsoon {min(years)}–{max(years)} ({len(years)} years; "
                 "cells present in at least 3 years; grey = steep terrain)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "15_persistence.png", dpi=140)
    plt.close(fig)
    # pairwise overlap of hot-spot sets between years
    sets = {y: set(map(tuple, pm.loc[(pm["year"] == y) & pm["hot"], ["ix", "iy"]].to_numpy())) for y in years}
    jac = [len(sets[a] & sets[b]) / max(1, len(sets[a] | sets[b])) for i, a in enumerate(years) for b in years[i + 1:]]
    summary = dict(years=[int(y) for y in years], n_cells=int(len(agg)),
                   hot_ge75=int((agg["hot_share"] >= 0.75).sum()), cold_ge75=int((agg["cold_share"] >= 0.75).sum()),
                   hot_ge50=int((agg["hot_share"] >= 0.5).sum()), cold_ge50=int((agg["cold_share"] >= 0.5).sum()),
                   hot_ever=int((agg["hot"] > 0).sum()), mean_jaccard_hot=float(np.mean(jac)) if jac else None,
                   mean_hot_per_year=float(pm.groupby("year")["hot"].sum().mean()))
    (OUT / "persistence_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Persistence:", summary)


def modis_figure():
    if not (OUT / "modis_check_cells.csv").exists():
        return
    cells, dates = pd.read_csv(OUT / "modis_check_cells.csv"), pd.read_csv(OUT / "modis_check_dates.csv")
    s = json.loads((OUT / "modis_check_summary.json").read_text())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    a1.hexbin(cells["modis"], cells["landsat"], gridsize=40, cmap="viridis", mincnt=1, bins="log")
    lim = [min(cells["modis"].min(), cells["landsat"].min()) - 1, max(cells["modis"].max(), cells["landsat"].max()) + 1]
    a1.plot(lim, lim, "r--", lw=1, label="1:1")
    a1.set_xlim(lim), a1.set_ylim(lim)
    a1.set_xlabel("MODIS Terra LST, 1 km (°C)"), a1.set_ylabel("Landsat 8/9 LST aggregated to 1 km (°C)")
    a1.set_title(f"(a) {s['n_pairs']} cell-dates, {s['n_dates']} dates: r = {s['r_pooled']:.2f}, bias = {s['bias']:+.1f} °C, "
                 f"RMSE = {s['rmse']:.1f} °C", fontsize=9.5)
    a1.legend(fontsize=8)
    d = dates.sort_values("date")
    a2.bar(range(len(d)), d["r"], color="#4c72b0")
    a2.set_xticks(range(len(d)), d["date"].str[2:], rotation=90, fontsize=6.5)
    a2.set_ylabel("Correlation (r) per date"), a2.set_ylim(0, 1)
    a2.set_title("(b) Agreement on each date", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "16_modis.png", dpi=140)
    plt.close(fig)


def main():
    S, C, LCm, G = load("composites_summary.csv"), load("composites_contrasts.csv"), load("composites_landcover.csv"), load("composites_gistar.csv")
    S = S[S["status"].astype(str).str.startswith("ok")]
    seasonal_figure(S, C, LCm)
    multiyear_figure(S, C)
    persistence_figure(G)
    modis_figure()
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()
