"""Build the heat island predictor stack from open data (Microsoft Planetary Computer).

Mirrors GEE/uhi_islamabad_rawalpindi.js so the result can be compared with an Earth Engine export.
  Landsat 8/9 Collection 2 Level-2 (May-June 2026) -> LST_C, NDVI, NDBI, MNDWI, N_OBS
  Copernicus DEM GLO-30                            -> ELEV, SLOPE
  ESA WorldCover 2021 (10 m)                       -> BUILT_FRAC, WATER_FRAC
Only the study-area window of each file is read (not the whole scene).

Output: data/uhi_stack_2026_PC.tif  (30 m, EPSG:32643, NoData -9999)
        outputs/tables/scene_screening.csv

Set SAM_CACHE to keep the raw windows somewhere other than data/cache.
"""
import math
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# A PostgreSQL/PostGIS install can leave PROJ_LIB/GDAL_DATA pointing at an incompatible database.
# Drop them so rasterio and pyproj use the copies bundled in their own wheels.
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_var, None)

import numpy as np
import pandas as pd
import planetary_computer as pc
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from scipy import ndimage
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("SAM_CACHE", ROOT / "data" / "cache"))
OUT_TIF = ROOT / "data" / "uhi_stack_2026_PC.tif"
OUT_TAB = ROOT / "outputs" / "tables"

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
BBOX = [72.90, 33.45, 73.25, 33.80]          # W, S, E, N - same AOI as the Earth Engine script
DATES = "2026-05-01/2026-06-30"
CRS = "EPSG:32643"
RES = 30
MIN_CLEAR_FRACTION = 0.85                     # keep a date if >= 85% of the AOI is clear
MAX_ST_UNCERTAINTY_K = 5
NODATA = -9999.0
BANDS = ["LST_C", "NDVI", "NDBI", "MNDWI", "N_OBS", "BUILT_FRAC", "WATER_FRAC", "ELEV", "SLOPE",
         "TREE_FRAC", "GRASS_SHRUB_FRAC", "CROP_FRAC", "BARE_FRAC"]


# ---------------------------------------------------------------- grid helpers
def master_grid():
    """30 m grid in UTM 43N, aligned to the Landsat pixel grid (edges at 15 m mod 30)."""
    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", CRS, *BBOX, densify_pts=21)
    left = math.floor((minx - 15) / RES) * RES + 15
    top = math.ceil((maxy - 15) / RES) * RES + 15
    right = math.ceil((maxx - 15) / RES) * RES + 15
    bottom = math.floor((miny - 15) / RES) * RES + 15
    w, h = int((right - left) / RES), int((top - bottom) / RES)
    return Affine(RES, 0, left, 0, -RES, top), w, h


def aoi_mask(transform, w, h):
    """True inside the lat/lon AOI rectangle (its edges curve slightly in UTM)."""
    t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    west, south, east, north = BBOX
    ring = []
    for x0, y0, x1, y1 in [(west, south, east, south), (east, south, east, north),
                           (east, north, west, north), (west, north, west, south)]:
        for f in np.linspace(0, 1, 25, endpoint=False):
            ring.append(t.transform(x0 + f * (x1 - x0), y0 + f * (y1 - y0)))
    return geometry_mask([Polygon(ring)], out_shape=(h, w), transform=transform, invert=True)


def read_window(href, transform, w, h, resampling=Resampling.nearest, nodata=None):
    """Read one band of a remote COG onto the master grid."""
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")
    with rasterio.Env(**env):
        with rasterio.open(href) as src:
            dst_nodata = src.nodata if nodata is None else nodata
            with WarpedVRT(src, crs=CRS, transform=transform, width=w, height=h,
                           resampling=resampling, nodata=dst_nodata) as vrt:
                return vrt.read(1)


def fetch_cached(jobs, workers=6):
    """jobs: {cache_name: (signed_href, kwargs)}. Returns {cache_name: array}; downloads only what is missing."""
    CACHE.mkdir(parents=True, exist_ok=True)
    result, todo = {}, {}
    for name, job in jobs.items():
        f = CACHE / f"{name}.npy"
        if f.exists():
            result[name] = np.load(f)
        else:
            todo[name] = job

    def run(item):
        name, (href, kw) = item
        arr = read_window(href, **kw)
        np.save(CACHE / f"{name}.npy", arr)
        return name, arr

    if todo:
        print(f"  downloading {len(todo)} windows ({len(result)} already cached)")
        with ThreadPoolExecutor(workers) as ex:
            for name, arr in ex.map(run, todo.items()):
                result[name] = arr
    return result


def landsat_jobs(items, keys, T, w, h):
    jobs = {}
    for it in items:
        for k in keys:
            jobs[f"{it.id}_{k}"] = (pc.sign(it.assets[k].href), dict(transform=T, w=w, h=h))
    return jobs


# ---------------------------------------------------------------- Landsat
def clear_mask(qa_pixel, qa_radsat, st_qa):
    """Bits 0-4 of QA_PIXEL = fill, dilated cloud, cirrus, cloud, cloud shadow; plus saturation and ST uncertainty."""
    return (((qa_pixel & 31) == 0) & (qa_radsat == 0) & (st_qa >= 0)
            & (st_qa.astype("float32") * 0.01 <= MAX_ST_UNCERTAINTY_K))


def nd(a, b):
    s = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / s
    out[~(s > 1e-4)] = np.nan
    return out


def main():
    T, w, h = master_grid()
    inside = aoi_mask(T, w, h)
    print(f"Master grid: {w} x {h} px at {RES} m, {inside.sum()} px inside the AOI "
          f"({inside.sum() * RES * RES / 1e6:.0f} km2)")

    cat = Client.open(STAC)
    items = [i for i in cat.search(collections=["landsat-c2-l2"], bbox=BBOX, datetime=DATES).items()
             if i.properties.get("platform") in ("landsat-8", "landsat-9")]
    by_date = defaultdict(list)
    for it in sorted(items, key=lambda i: i.datetime):
        by_date[it.datetime.date().isoformat()].append(it)

    # Check the scale factors the catalog advertises against the ones used below
    sample = items[0]
    for key, scale, offset in [("lwir11", 0.00341802, 149.0), ("red", 0.0000275, -0.2), ("qa", 0.01, None)]:
        rb = sample.assets[key].extra_fields.get("raster:bands", [{}])[0]
        print(f"  {key}: catalog scale={rb.get('scale')} offset={rb.get('offset')} (script uses {scale}, {offset})")

    # --- 1. screen every date by the clear fraction of the AOI
    print("Screening dates ...")
    qa_jobs = landsat_jobs(items, ["qa_pixel", "qa_radsat", "qa"], T, w, h)
    qa = fetch_cached(qa_jobs)
    rows = []
    for d, its in by_date.items():
        clear = np.zeros((h, w), bool)
        for it in its:
            clear |= clear_mask(qa[f"{it.id}_qa_pixel"], qa[f"{it.id}_qa_radsat"], qa[f"{it.id}_qa"])
        rows.append(dict(date=d, satellite=its[0].properties["platform"], n_scenes=len(its),
                         scene_cloud_pct=" / ".join(f"{i.properties.get('eo:cloud_cover'):.1f}" for i in its),
                         clear_fraction=round(float(clear[inside].mean()), 3)))
    table = pd.DataFrame(rows)
    table["used"] = table["clear_fraction"] >= MIN_CLEAR_FRACTION
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_TAB / "scene_screening.csv", index=False)
    print(table.to_string(index=False))
    chosen = table.loc[table["used"], "date"].tolist()
    if len(chosen) < 2:
        raise SystemExit(f"Only {len(chosen)} date(s) reach {MIN_CLEAR_FRACTION:.0%} clear; lower MIN_CLEAR_FRACTION or widen DATES.")
    print("Using", len(chosen), "dates:", chosen)

    # --- 2. fetch the remaining bands for the chosen dates
    chosen_items = [it for d in chosen for it in by_date[d]]
    band_keys = ["lwir11", "green", "red", "nir08", "swir16"]
    data = fetch_cached(landsat_jobs(chosen_items, band_keys, T, w, h))

    lst_d, ndvi_d, ndbi_d, mndwi_d = [], [], [], []
    for d in chosen:
        lst, ndvi, ndbi, mndwi = (np.full((h, w), np.nan, "float32") for _ in range(4))
        for it in by_date[d]:                          # fill gaps from the second row of the same date
            g = lambda k: data[f"{it.id}_{k}"]
            clear = clear_mask(qa[f"{it.id}_qa_pixel"], qa[f"{it.id}_qa_radsat"], qa[f"{it.id}_qa"]) & (g("lwir11") > 0)
            sr = {k: g(k).astype("float32") * 0.0000275 - 0.2 for k in ("green", "red", "nir08", "swir16")}
            for band in sr.values():                   # USGS valid range for surface reflectance is 0-1
                band[(band < 0) | (band > 1)] = np.nan
            new = clear & np.isnan(lst)
            lst[new] = (g("lwir11").astype("float32") * 0.00341802 + 149.0 - 273.15)[new]
            ndvi[new] = nd(sr["nir08"], sr["red"])[new]
            ndbi[new] = nd(sr["swir16"], sr["nir08"])[new]
            mndwi[new] = nd(sr["green"], sr["swir16"])[new]
        for lst_list, arr in ((lst_d, lst), (ndvi_d, ndvi), (ndbi_d, ndbi), (mndwi_d, mndwi)):
            lst_list.append(arr)

    with np.errstate(all="ignore"):
        comp = {name: np.nanmean(np.stack(arrs), axis=0)
                for name, arrs in (("LST_C", lst_d), ("NDVI", ndvi_d), ("NDBI", ndbi_d), ("MNDWI", mndwi_d))}
    n_obs = np.sum(~np.isnan(np.stack(lst_d)), axis=0).astype("float32")

    # --- 3. elevation and slope (Copernicus DEM GLO-30)
    print("Fetching DEM ...")
    dem_items = list(cat.search(collections=["cop-dem-glo-30"], bbox=BBOX).items())
    dem_jobs = {f"dem_{it.id}": (pc.sign(it.assets["data"].href),
                                  dict(transform=T, w=w, h=h, resampling=Resampling.bilinear, nodata=-9999))
                for it in dem_items}
    elev = np.full((h, w), np.nan, "float32")
    for tile in fetch_cached(dem_jobs).values():
        tile = tile.astype("float32")
        tile[tile == -9999] = np.nan
        elev = np.where(np.isnan(elev), tile, elev)
    gap = np.isnan(elev)
    if gap.any():
        idx = ndimage.distance_transform_edt(gap, return_distances=False, return_indices=True)
        elev = elev[tuple(idx)]
    gy, gx = np.gradient(elev, RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")

    # --- 4. built-up and water fraction (ESA WorldCover 2021, 10 m -> 30 m)
    print("Fetching WorldCover ...")
    T10 = Affine(RES / 3, 0, T.c, 0, -RES / 3, T.f)
    wc_items = list(cat.search(collections=["esa-worldcover"], bbox=BBOX, datetime="2021-01-01/2021-12-31").items())
    wc_jobs = {f"wc_{it.id}": (pc.sign(it.assets["map"].href), dict(transform=T10, w=w * 3, h=h * 3))
               for it in wc_items}
    wc = np.zeros((h * 3, w * 3), "uint8")
    for tile in fetch_cached(wc_jobs).values():
        wc = np.where(wc == 0, tile, wc)
    def fraction(classes):
        return np.isin(wc, classes).reshape(h, 3, w, 3).mean(axis=(1, 3)).astype("float32")

    # WorldCover classes: 10 tree, 20 shrub, 30 grass, 40 crop, 50 built-up, 60 bare/sparse, 80 water
    built, water = fraction([50]), fraction([80])
    tree, grass_shrub, crop, bare = fraction([10]), fraction([20, 30]), fraction([40]), fraction([60])

    # --- 5. write the stack
    layers = dict(comp, N_OBS=n_obs, BUILT_FRAC=built, WATER_FRAC=water, ELEV=elev, SLOPE=slope,
                  TREE_FRAC=tree, GRASS_SHRUB_FRAC=grass_shrub, CROP_FRAC=crop, BARE_FRAC=bare)
    stack = np.stack([layers[b] for b in BANDS]).astype("float32")
    stack[:, ~inside] = np.nan
    out = np.where(np.isnan(stack), NODATA, stack).astype("float32")
    OUT_TIF.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(OUT_TIF, "w", driver="GTiff", dtype="float32", count=len(BANDS), height=h, width=w,
                       crs=CRS, transform=T, nodata=NODATA, compress="deflate", tiled=True) as dst:
        dst.write(out)
        for i, name in enumerate(BANDS, 1):
            dst.set_band_description(i, name)

    print(f"\nWrote {OUT_TIF}")
    for i, name in enumerate(BANDS):
        v = stack[i][inside & ~np.isnan(stack[i])]
        print(f"  {name:11s} valid {v.size / inside.sum():6.1%}  min {v.min():9.3f}  mean {v.mean():9.3f}  max {v.max():9.3f}")


if __name__ == "__main__":
    main()
