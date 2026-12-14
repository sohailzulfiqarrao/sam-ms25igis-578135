"""Aggregate the 30 m stack to a 500 m grid (zonal means), filter the cells, and save them.

Equivalent of ArcGIS Pro: Create Fishnet + Zonal Statistics as Table (mean) + join.
Pixels are assigned to the cell that contains their centre, as Zonal Statistics does.

Outputs: data/grid500.csv, data/grid500.gpkg, outputs/figures/00_stack_preview.png
"""
import os
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_var, None)

from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import box

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TIF = ROOT / "data" / "uhi_stack_2026_PC.tif"
FIG = ROOT / "outputs" / "figures"
CELL = 500                       # metres
MIN_COVER = 0.8                  # share of the cell inside the AOI
MIN_LST_VALID = 0.6              # share of the cell's pixels with a full-date LST
MAX_WATER = 0.5                  # drop cells that are mostly water (Rawal Lake)
MODEL_VARS = ["LST_C", "NDVI", "NDBI", "MNDWI", "BUILT_FRAC", "ELEV", "SLOPE"]


def main():
    with rasterio.open(TIF) as src:
        arr = src.read().astype("float64")
        names = list(src.descriptions)
        T, crs, nodata = src.transform, src.crs, src.nodata
    arr[arr == nodata] = np.nan
    L = dict(zip(names, arr))
    inside = ~np.isnan(L["N_OBS"])
    n_dates = int(np.nanmax(L["N_OBS"]))

    # Use only pixels seen on every date, so cells are not compared on different date sets
    full = L["N_OBS"] == n_dates
    for k in ("LST_C", "NDVI", "NDBI", "MNDWI"):
        L[k] = np.where(full, L[k], np.nan)
    print(f"Pixels with all {n_dates} dates valid: {full[inside].mean():.1%} of the AOI")

    rows, cols = np.indices(L["LST_C"].shape)
    x = T.c + (cols + 0.5) * T.a
    y = T.f + (rows + 0.5) * T.e
    df = pd.DataFrame({"ix": np.floor(x / CELL).astype(int)[inside], "iy": np.floor(y / CELL).astype(int)[inside]})
    value_cols = [n for n in names if n != "N_OBS"]
    for n in value_cols:
        df[n] = L[n][inside]

    g = df.groupby(["ix", "iy"])
    cells = g[value_cols].mean()
    cells["n_pix"] = g.size()
    cells["lst_valid"] = g["LST_C"].count() / cells["n_pix"]
    cells = cells.reset_index()
    cells["x_c"] = (cells["ix"] + 0.5) * CELL
    cells["y_c"] = (cells["iy"] + 0.5) * CELL
    cells["cell_id"] = np.arange(1, len(cells) + 1)

    print(f"Cells touching the AOI: {len(cells)}")
    keep = cells["n_pix"] >= MIN_COVER * (CELL / 30) ** 2
    print(f"  after >= {MIN_COVER:.0%} inside the AOI: {keep.sum()}")
    keep &= cells["lst_valid"] >= MIN_LST_VALID
    print(f"  after >= {MIN_LST_VALID:.0%} valid LST: {keep.sum()}")
    keep &= cells["WATER_FRAC"] <= MAX_WATER
    print(f"  after dropping water cells (> {MAX_WATER:.0%} water): {keep.sum()}")
    keep &= cells[MODEL_VARS].notna().all(axis=1)
    print(f"  after complete cases: {keep.sum()}")
    out = cells[keep].reset_index(drop=True)

    out.to_csv(ROOT / "data" / "grid500.csv", index=False)
    geom = [box(i * CELL, j * CELL, (i + 1) * CELL, (j + 1) * CELL) for i, j in zip(out["ix"], out["iy"])]
    gpd.GeoDataFrame(out, geometry=geom, crs=crs).to_file(ROOT / "data" / "grid500.gpkg", driver="GPKG")

    print("\nCell summary (retained cells):")
    print(out[MODEL_VARS + ["lst_valid"]].describe().round(3).T.to_string())
    print("\nCorrelation with LST_C:")
    print(out[MODEL_VARS].corr()["LST_C"].round(3).to_string())

    # ---- preview figure of the 30 m layers
    FIG.mkdir(parents=True, exist_ok=True)
    extent = (T.c, T.c + T.a * arr.shape[2], T.f + T.e * arr.shape[1], T.f)
    panels = [("LST_C", "LST (deg C)", "inferno"), ("NDVI", "NDVI", "YlGn"), ("BUILT_FRAC", "Built-up fraction", "Greys"),
              ("ELEV", "Elevation (m)", "terrain"), ("MNDWI", "MNDWI", "Blues"), ("SLOPE", "Slope (deg)", "magma")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.5))
    for ax, (k, title, cmap) in zip(axes.ravel(), panels):
        im = ax.imshow(np.ma.masked_invalid(L[k]), extent=extent, cmap=cmap)
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle(f"Islamabad-Rawalpindi: 30 m layers (LST = mean of {n_dates} Landsat 8/9 dates, May-June 2026)")
    fig.tight_layout()
    fig.savefig(FIG / "00_stack_preview.png", dpi=110)
    print("\nSaved", FIG / "00_stack_preview.png")


if __name__ == "__main__":
    main()
