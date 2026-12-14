"""Study area maps and facts.

Outputs: outputs/figures/10_study_area_context.png  (regional hillshade with the study area outlined)
         outputs/figures/11_study_area_detail.png   (terrain and land cover of the study area)
         outputs/tables/study_area_stats.csv, study_area_stats.json

The regional terrain comes from the Copernicus DEM on the Planetary Computer (same source as the analysis).
City and landmark positions are approximate and for orientation only.
"""
import os
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_var, None)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FIG, ROOT, TAB, save_json  # noqa: E402

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import planetary_computer as pc  # noqa: E402
import rasterio  # noqa: E402
from pyproj import Transformer  # noqa: E402
from pystac_client import Client  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from rasterio.vrt import WarpedVRT  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
CACHE = Path(os.environ.get("SAM_CACHE", ROOT / "data" / "cache"))
REGION = (72.20, 33.00, 74.00, 34.20)            # W, S, E, N
AOI = (72.90, 33.45, 73.25, 33.80)
STEP = 0.0015                                    # degrees, about 150 m
CITIES = {"Islamabad": (73.0479, 33.6844), "Rawalpindi": (73.0169, 33.5651), "Murree": (73.3943, 33.9070),
          "Taxila": (72.8397, 33.7463), "Haripur": (72.9337, 33.9946), "Gujar Khan": (73.3050, 33.2540)}
LANDMARKS = {"Blue Area": (73.0560, 33.7100), "Saddar": (73.0470, 33.5973), "Rawal Lake": (73.1250, 33.7050),
             "Chaklala": (73.0990, 33.5617)}
HALO = [pe.withStroke(linewidth=2.4, foreground="white")]
NE_COUNTRIES = DATA / "natural_earth" / "ne_50m_admin_0_countries.zip"      # Natural Earth, public domain


def add_locator(ax):
    """Small inset showing where the region sits in Pakistan (Natural Earth country outlines)."""
    import geopandas as gpd
    ne = gpd.read_file(f"zip://{NE_COUNTRIES}")
    inset = ax.inset_axes([0.70, 0.015, 0.29, 0.40])
    ne.cx[56:82, 18:42].plot(ax=inset, color="#e6e6e6", edgecolor="#9a9a9a", lw=0.5)
    ne[ne["ADMIN"] == "Pakistan"].plot(ax=inset, color="#9ecae1", edgecolor="#08519c", lw=0.9)
    W, S, E, N = REGION
    inset.add_patch(Rectangle((W - 0.3, S - 0.3), (E - W) + 0.6, (N - S) + 0.6, fill=False, ec="#d7191c", lw=1.8))
    inset.text(69.3, 29.8, "PAKISTAN", fontsize=7.5, fontweight="bold", color="#08519c", ha="center")
    inset.text(72.4, 36.3, "study region", fontsize=6.5, color="#d7191c", ha="center")
    inset.set_xlim(60, 78), inset.set_ylim(23, 37.6)
    inset.set_aspect(1 / np.cos(np.radians(30)), adjustable="box")
    inset.set_xticks([]), inset.set_yticks([])
    inset.set_xlabel(""), inset.set_ylabel("")                  # geopandas adds axis labels by default
    inset.text(60.4, 36.9, "Location in Pakistan", fontsize=7.5, fontweight="bold", va="top", ha="left")
    for sp in inset.spines.values():
        sp.set_linewidth(1.2)


def regional_dem():
    f = CACHE / "regional_dem.npy"
    if f.exists():
        return np.load(f)
    W, S, E, N = REGION
    w, h = int(round((E - W) / STEP)), int(round((N - S) / STEP))
    T = from_origin(W, N, STEP, STEP)
    z = np.full((h, w), np.nan, "float32")
    items = list(Client.open(STAC).search(collections=["cop-dem-glo-30"], bbox=list(REGION)).items())
    print(f"  reading {len(items)} DEM tiles")
    for it in items:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4"):
            with rasterio.open(pc.sign(it.assets["data"].href)) as src:
                with WarpedVRT(src, crs="EPSG:4326", transform=T, width=w, height=h,
                               resampling=Resampling.average, nodata=-9999) as vrt:
                    a = vrt.read(1).astype("float32")
        a[a == -9999] = np.nan
        z = np.where(np.isnan(z), a, z)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, z)
    return z


def context_map():
    z = regional_dem()
    W, S, E, N = REGION
    zz = np.where(np.isnan(z), np.nanmean(z), z)
    dx, dy = STEP * 111320 * np.cos(np.radians(33.6)), STEP * 110574
    rgb = LightSource(azdeg=315, altdeg=40).shade(zz, cmap=plt.cm.terrain, vert_exag=3, dx=dx, dy=dy,
                                                  blend_mode="soft", vmin=300, vmax=2400)
    fig, ax = plt.subplots(figsize=(10.5, 7.6))
    ax.imshow(rgb, extent=(W, E, S, N), interpolation="bilinear")
    aw, as_, ae, an = AOI
    ax.add_patch(Rectangle((aw, as_), ae - aw, an - as_, fill=False, ec="#d7191c", lw=2.4, zorder=5))
    ax.text(ae + 0.015, an - 0.01, "Study area\n1,261 km²", color="#d7191c", fontsize=9.5, fontweight="bold",
            va="top", path_effects=HALO, zorder=6)
    for name, (lon, lat) in CITIES.items():
        ax.plot(lon, lat, "o", ms=5.5, mfc="black", mec="white", zorder=6)
        left = name == "Gujar Khan"                         # keep this label clear of the inset
        ax.text(lon + (-0.02 if left else 0.02), lat + 0.015, name, fontsize=9, path_effects=HALO, zorder=6,
                ha="right" if left else "left")
    for txt, lon, lat, rot in (("Margalla Hills", 72.96, 33.845, 12), ("Murree Hills", 73.33, 34.07, 0),
                               ("Pothohar Plateau", 73.15, 33.10, 0)):
        ax.text(lon, lat, txt, fontsize=9, style="italic", color="#3b2f1a", ha="center", rotation=rot,
                path_effects=HALO, zorder=6)
    ax.set_xlim(W, E), ax.set_ylim(S, N)
    ax.set_xticks(np.arange(72.4, 74.0, 0.4)), ax.set_yticks(np.arange(33.0, 34.3, 0.3))
    ax.set_xticklabels([f"{v:.1f}°E" for v in np.arange(72.4, 74.0, 0.4)])
    ax.set_yticklabels([f"{v:.1f}°N" for v in np.arange(33.0, 34.3, 0.3)])
    ax.tick_params(labelsize=8)
    ax.grid(color="white", alpha=0.35, lw=0.5)
    km = 20 / (111.32 * np.cos(np.radians(33.6)))                         # 20 km in degrees of longitude
    ax.plot([W + 0.06, W + 0.06 + km], [S + 0.06, S + 0.06], "k-", lw=4, zorder=7)
    ax.text(W + 0.06 + km / 2, S + 0.085, "20 km", ha="center", fontsize=8.5, path_effects=HALO, zorder=7)
    ax.annotate("N", xy=(0.95, 0.95), xytext=(0.95, 0.84), xycoords="axes fraction", ha="center", fontsize=12,
                fontweight="bold", arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6),
                path_effects=HALO)
    ax.set_title("Regional setting: Islamabad–Rawalpindi on the northern Pothohar Plateau, below the Margalla and Murree hills",
                 fontsize=10.5)
    ax.set_xlabel("Copernicus DEM GLO-30 hillshade, shaded by elevation (300–2,400 m). City positions approximate. "
                  "Inset: Natural Earth country outlines", fontsize=7.5)
    add_locator(ax)
    fig.tight_layout()
    fig.savefig(FIG / "10_study_area_context.png", dpi=140)
    plt.close(fig)


def detail_map():
    with rasterio.open(DATA / "uhi_stack_2026_PC.tif") as src:
        arr, names, T, nodata = src.read().astype("float64"), list(src.descriptions), src.transform, src.nodata
    arr[arr == nodata] = np.nan
    L = dict(zip(names, arr))
    inside = ~np.isnan(L["N_OBS"])
    h, w = inside.shape
    extent = (T.c, T.c + T.a * w, T.f + T.e * h, T.f)
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)

    # ---- facts
    area_km2 = inside.sum() * 0.03 * 0.03
    classes = [("Built-up", "BUILT_FRAC", "#fa0000"), ("Trees", "TREE_FRAC", "#006400"),
               ("Grass / shrub", "GRASS_SHRUB_FRAC", "#c8d76e"), ("Cropland", "CROP_FRAC", "#f096ff"),
               ("Bare / sparse", "BARE_FRAC", "#b4b4b4"), ("Water", "WATER_FRAC", "#0064c8")]
    shares = {name: float(np.nanmean(L[key][inside])) for name, key, _ in classes}
    stats = dict(area_km2=float(area_km2), elev_min=float(np.nanmin(L["ELEV"][inside])),
                 elev_mean=float(np.nanmean(L["ELEV"][inside])), elev_max=float(np.nanmax(L["ELEV"][inside])),
                 slope_mean=float(np.nanmean(L["SLOPE"][inside])),
                 share_slope_gt10=float(np.nanmean((L["SLOPE"] > 10)[inside])),
                 land_cover_share=shares)
    rows = [("Extent (longitude)", "72.90°–73.25° E"), ("Extent (latitude)", "33.45°–33.80° N"),
            ("Area", f"{area_km2:,.0f} km²"), ("Map projection used", "UTM zone 43N (EPSG:32643)"),
            ("Elevation (min / mean / max)", f"{stats['elev_min']:,.0f} / {stats['elev_mean']:,.0f} / {stats['elev_max']:,.0f} m"),
            ("Mean slope", f"{stats['slope_mean']:.1f}°"),
            ("Area with slope above 10°", f"{100 * stats['share_slope_gt10']:.0f}%")]
    rows += [(f"{name} (share of area)", f"{100 * v:.1f}%") for name, v in shares.items()]
    pd.DataFrame(rows, columns=["item", "value"]).to_csv(TAB / "study_area_stats.csv", index=False)
    save_json(stats, "study_area_stats.json")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 8.2))
    # ---- terrain
    elev = np.where(np.isnan(L["ELEV"]), np.nanmean(L["ELEV"]), L["ELEV"])
    rgb = LightSource(azdeg=315, altdeg=40).shade(elev, cmap=plt.cm.terrain, vert_exag=2, dx=30, dy=30,
                                                  blend_mode="soft", vmin=380, vmax=1600)
    rgb[~inside] = 1
    a1.imshow(rgb, extent=extent, interpolation="nearest")
    sm = plt.cm.ScalarMappable(cmap=plt.cm.terrain, norm=plt.Normalize(380, 1600))
    fig.colorbar(sm, ax=a1, shrink=0.65, label="Elevation (m)")
    a1.set_title("Terrain: Margalla foothills (north), gentle plain (south)", fontsize=11)
    # ---- land cover
    dominant = np.argmax(np.nan_to_num(np.stack([L[k] for _, k, _ in classes]), nan=-1.0), axis=0)
    lc = np.array([matplotlib.colors.to_rgb(c) for _, _, c in classes])[dominant]
    lc[~inside] = 1
    a2.imshow(lc, extent=extent, interpolation="nearest")
    a2.legend(handles=[Patch(color=c, label=f"{n} ({100 * shares[n]:.0f}%)") for n, _, c in classes], loc="lower right",
              fontsize=8.5, title="Dominant class (share of area)", title_fontsize=8.5, framealpha=0.95)
    a2.set_title("Land cover (ESA WorldCover 2021, dominant class per 30 m pixel)", fontsize=11)
    for ax in (a1, a2):
        ax.set_xticks([]), ax.set_yticks([])
        for name, (lon, lat) in LANDMARKS.items():
            x, y = to_utm.transform(lon, lat)
            ax.plot(x, y, marker="*", color="black", ms=10, mec="white", zorder=5)
            ax.text(x + 300, y + 300, name, fontsize=8.5, path_effects=HALO, zorder=5)
        x0, _, y0, _ = extent
        ax.plot([x0 + 1000, x0 + 6000], [y0 + 1200, y0 + 1200], "k-", lw=4)
        ax.text(x0 + 3500, y0 + 1700, "5 km", ha="center", fontsize=8.5, path_effects=HALO)
        ax.annotate("N", xy=(0.94, 0.96), xytext=(0.94, 0.88), xycoords="axes fraction", ha="center", fontsize=12,
                    fontweight="bold", arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6), path_effects=HALO)
    fig.suptitle("Study area: Islamabad–Rawalpindi (72.90–73.25° E, 33.45–33.80° N). Landmark positions approximate",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "11_study_area_detail.png", dpi=130)
    plt.close(fig)
    print(pd.DataFrame(rows, columns=["item", "value"]).to_string(index=False))


if __name__ == "__main__":
    context_map()
    detail_map()
    print("Saved study-area figures")
