"""Shared helpers for the multi-season analysis.

Generalises scripts 02-06 (one season) to any date window: scene screening, composites, 500 m cells and the
per-composite models (OLS, spatial error, GWR, random forest with spatial blocks, Gi*, land-cover contrasts).
Set SAM_CACHE to choose where the raw Landsat windows are cached (they need several GB for the full run).
"""
import os
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_var, None)

import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import esda
import numpy as np
import pandas as pd
import planetary_computer as pc
import rasterio
import spreg
import statsmodels.api as sm
from esda.getisord import G_Local
from mgwr.gwr import GWR
from mgwr.sel_bw import Sel_BW
from pyproj import Transformer
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from scipy.stats import norm
from shapely.geometry import Polygon
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from common import PREDICTORS, design, fdr, knn_weights

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("SAM_CACHE", ROOT / "data" / "cache_multi"))
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
BBOX = [72.90, 33.45, 73.25, 33.80]
CRS = "EPSG:32643"
RES = 30
MIN_CLEAR_FRACTION = 0.85          # keep a date if >= 85% of the study area is clear
MAX_DATES = 6                      # at most the six clearest dates per composite (as in the single-season analysis)
MIN_DATES = 2                      # fewer dates than this: composite is skipped
MAX_ST_UNCERTAINTY_K = 5
MAX_SLOPE = 10.0
STATIC_BANDS = ["BUILT_FRAC", "WATER_FRAC", "ELEV", "SLOPE", "TREE_FRAC", "GRASS_SHRUB_FRAC", "CROP_FRAC", "BARE_FRAC"]
MODEL_VARS = ["LST_C", "NDVI", "NDBI", "MNDWI", "BUILT_FRAC", "ELEV", "SLOPE"]
LC = {"Built-up": "BUILT_FRAC", "Bare / sparse": "BARE_FRAC", "Cropland": "CROP_FRAC", "Trees": "TREE_FRAC",
      "Grass / shrub": "GRASS_SHRUB_FRAC"}
CONTRASTS = {"Built-up - Cropland": ([0], [2]), "Built-up - Bare / sparse": ([0], [1]), "Built-up - Trees": ([0], [3]),
             "Built-up - Grass / shrub": ([0], [4]), "Built-up - open land (crop+bare+grass)": ([0], [1, 2, 4])}

_catalog = None


def catalog():
    global _catalog
    if _catalog is None:
        _catalog = Client.open(STAC)
    return _catalog


# ---------------------------------------------------------------- grid helpers (same grid as the single-season analysis)
def master_grid():
    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", CRS, *BBOX, densify_pts=21)
    left = math.floor((minx - 15) / RES) * RES + 15
    top = math.ceil((maxy - 15) / RES) * RES + 15
    right = math.ceil((maxx - 15) / RES) * RES + 15
    bottom = math.floor((miny - 15) / RES) * RES + 15
    return Affine(RES, 0, left, 0, -RES, top), int((right - left) / RES), int((top - bottom) / RES)


def aoi_mask(T, w, h):
    t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    west, south, east, north = BBOX
    ring = []
    for x0, y0, x1, y1 in [(west, south, east, south), (east, south, east, north),
                           (east, north, west, north), (west, north, west, south)]:
        for f in np.linspace(0, 1, 25, endpoint=False):
            ring.append(t.transform(x0 + f * (x1 - x0), y0 + f * (y1 - y0)))
    return geometry_mask([Polygon(ring)], out_shape=(h, w), transform=T, invert=True)


def read_window(href, transform, w, h, resampling=Resampling.nearest, nodata=None, src_nodata=None):
    """Read one band of a remote COG onto the grid. src_nodata overrides the file's own nodata value
    (needed for quality bands where the nodata value, 0, is also a valid 'good' flag)."""
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")
    extra = {} if src_nodata is None else dict(src_nodata=src_nodata)
    with rasterio.Env(**env):
        with rasterio.open(href) as src:
            dst_nodata = src.nodata if nodata is None else nodata
            with WarpedVRT(src, crs=CRS, transform=transform, width=w, height=h, resampling=resampling,
                           nodata=dst_nodata, **extra) as vrt:
                return vrt.read(1)


def fetch_cached(jobs, workers=8):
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
        for attempt in range(4):                               # transient network failures are common
            try:
                arr = read_window(href, **kw)
                break
            except Exception:
                if attempt == 3:                               # give up on this file only; callers skip the frame
                    print(f"  [warn] could not read {name}", flush=True)
                    return name, None
                time.sleep(3 * (attempt + 1))
        np.save(CACHE / f"{name}.npy", arr)
        return name, arr

    if todo:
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


def clear_mask(qa_pixel, qa_radsat, st_qa):
    return (((qa_pixel & 31) == 0) & (qa_radsat == 0) & (st_qa >= 0)
            & (st_qa.astype("float32") * 0.01 <= MAX_ST_UNCERTAINTY_K))


def nd(a, b):
    s = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / s
    out[~(s > 1e-4)] = np.nan
    return out


# ---------------------------------------------------------------- scenes and composites
def find_items(start, end):
    """Landsat 8/9 items between two timestamps (inclusive), grouped by acquisition date."""
    for attempt in range(5):                                   # the service occasionally resets connections
        try:
            search = catalog().search(collections=["landsat-c2-l2"], bbox=BBOX, datetime=f"{start}/{end}")
            items = [i for i in search.items() if i.properties.get("platform") in ("landsat-8", "landsat-9")]
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    by_date = defaultdict(list)
    for it in sorted(items, key=lambda i: i.datetime):
        by_date[it.datetime.date().isoformat()].append(it)
    return dict(by_date)


def screen_dates(by_date, T, w, h, inside):
    """Clear fraction of the study area for every date; returns (table, quality-band arrays)."""
    items = [it for its in by_date.values() for it in its]
    qa = fetch_cached(landsat_jobs(items, ["qa_pixel", "qa_radsat", "qa"], T, w, h))
    rows = []
    for d, its in list(by_date.items()):
        its = [it for it in its if all(qa.get(f"{it.id}_{k}") is not None for k in ("qa_pixel", "qa_radsat", "qa"))]
        if not its:                                            # no readable frame for this date
            del by_date[d]
            continue
        by_date[d] = its
        clear = np.zeros((h, w), bool)
        for it in its:
            clear |= clear_mask(qa[f"{it.id}_qa_pixel"], qa[f"{it.id}_qa_radsat"], qa[f"{it.id}_qa"])
        rows.append(dict(date=d, satellite=its[0].properties["platform"], n_frames=len(its),
                         clear_fraction=round(float(clear[inside].mean()), 3)))
    return pd.DataFrame(rows), qa


def choose_dates(table):
    ok = table[table["clear_fraction"] >= MIN_CLEAR_FRACTION].sort_values("clear_fraction", ascending=False)
    return sorted(ok["date"].head(MAX_DATES).tolist())


def date_mosaic(its, data, qa, h, w):
    """LST (deg C), NDVI, NDBI, MNDWI for one date; the second frame fills gaps of the first."""
    lst, ndvi, ndbi, mndwi = (np.full((h, w), np.nan, "float32") for _ in range(4))
    for it in its:
        if any(data.get(f"{it.id}_{k}") is None for k in ("lwir11", "green", "red", "nir08", "swir16")):
            continue                                           # a band could not be read: skip this frame
        g = {k: data[f"{it.id}_{k}"] for k in ("lwir11", "green", "red", "nir08", "swir16")}
        clear = clear_mask(qa[f"{it.id}_qa_pixel"], qa[f"{it.id}_qa_radsat"], qa[f"{it.id}_qa"]) & (g["lwir11"] > 0)
        sr = {k: g[k].astype("float32") * 0.0000275 - 0.2 for k in ("green", "red", "nir08", "swir16")}
        for band in sr.values():
            band[(band < 0) | (band > 1)] = np.nan
        new = clear & np.isnan(lst)
        lst[new] = (g["lwir11"].astype("float32") * 0.00341802 + 149.0 - 273.15)[new]
        ndvi[new] = nd(sr["nir08"], sr["red"])[new]
        ndbi[new] = nd(sr["swir16"], sr["nir08"])[new]
        mndwi[new] = nd(sr["green"], sr["swir16"])[new]
    return lst, ndvi, ndbi, mndwi


def composite(chosen, by_date, qa, T, w, h):
    items = [it for d in chosen for it in by_date[d]]
    data = fetch_cached(landsat_jobs(items, ["lwir11", "green", "red", "nir08", "swir16"], T, w, h))
    stacks = [date_mosaic(by_date[d], data, qa, h, w) for d in chosen]
    out = {}
    with np.errstate(all="ignore"):
        for j, name in enumerate(("LST_C", "NDVI", "NDBI", "MNDWI")):
            out[name] = np.nanmean(np.stack([s[j] for s in stacks]), axis=0)
    out["N_OBS"] = np.sum(~np.isnan(np.stack([s[0] for s in stacks])), axis=0).astype("float32")
    return out


def load_static():
    with rasterio.open(ROOT / "data" / "uhi_stack_2026_PC.tif") as src:
        arr, names, nodata = src.read().astype("float64"), list(src.descriptions), src.nodata
    arr[arr == nodata] = np.nan
    static = {n: arr[names.index(n)] for n in STATIC_BANDS}
    return static, ~np.isnan(static["ELEV"])


def make_cells(layers, static, inside, T, cell=500, min_cover=0.8, min_lst_valid=0.6, max_water=0.5):
    """500 m cell means (pixels valid on every date), then the same filters as the single-season grid."""
    n_dates = int(np.nanmax(layers["N_OBS"]))
    full = layers["N_OBS"] == n_dates
    L = {k: np.where(full, layers[k], np.nan) for k in ("LST_C", "NDVI", "NDBI", "MNDWI")}
    L.update(static)
    rows, cols = np.indices(inside.shape)
    x, y = T.c + (cols + 0.5) * T.a, T.f + (rows + 0.5) * T.e
    df = pd.DataFrame({"ix": np.floor(x / cell).astype(int)[inside], "iy": np.floor(y / cell).astype(int)[inside]})
    value_cols = list(L)
    for n_ in value_cols:
        df[n_] = L[n_][inside]
    g = df.groupby(["ix", "iy"])
    cells = g[value_cols].mean()
    cells["n_pix"] = g.size()
    cells["lst_valid"] = g["LST_C"].count() / cells["n_pix"]
    cells = cells.reset_index()
    cells["x_c"], cells["y_c"] = (cells["ix"] + 0.5) * cell, (cells["iy"] + 0.5) * cell
    keep = cells["n_pix"] >= min_cover * (cell / 30) ** 2
    keep &= cells["lst_valid"] >= min_lst_valid
    keep &= cells["WATER_FRAC"] <= max_water
    keep &= cells[MODEL_VARS].notna().all(axis=1)
    out = cells[keep].reset_index(drop=True)
    out["cell_id"] = np.arange(1, len(out) + 1)
    return out, len(cells)


# ---------------------------------------------------------------- statistics
def moran(values, w, perms=499):
    np.random.seed(0)
    m = esda.Moran(np.asarray(values, float).ravel(), w, permutations=perms)
    return float(m.I)


def r2(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def analyse(cells, label):
    """All per-composite statistics. Returns (summary dict, contrast rows, land-cover rows, Gi* table)."""
    dom = cells[cells["SLOPE"] <= MAX_SLOPE].reset_index(drop=True)
    y = dom["LST_C"].to_numpy()
    Xd = design(dom)
    Xc = sm.add_constant(Xd)
    ols = sm.OLS(y, Xc).fit()
    w = knn_weights(dom)
    s = dict(composite=label, status="ok", n_cells=len(cells), n_primary=len(dom), lst_mean=float(y.mean()),
             lst_sd=float(y.std()), ndvi_mean=float(dom["NDVI"].mean()), moran_lst=moran(y, w),
             ols_r2=float(ols.rsquared), ols_aic=float(ols.aic), moran_resid_ols=moran(ols.resid, w))
    for k in PREDICTORS:
        s[f"ols_b_{k}"] = float(ols.params[k])
        s[f"ols_se_{k}"] = float(ols.bse[k])

    # spatial error model (maximum likelihood)
    try:
        err = spreg.ML_Error(y.reshape(-1, 1), Xd.to_numpy(), w, name_y="LST_C", name_x=PREDICTORS)
        betas, se = np.asarray(err.betas).ravel(), np.asarray(err.std_err).ravel()
        s.update(err_lambda=float(betas[-1]), err_aic=float(err.aic), moran_resid_err=moran(err.e_filtered, w))
        for j, k in enumerate(PREDICTORS, 1):
            s[f"err_b_{k}"], s[f"err_se_{k}"] = float(betas[j]), float(se[j])
    except Exception as exc:                                  # keep going; record the failure
        s["err_note"] = f"spatial error failed: {str(exc)[:60]}"

    # GWR and spatial block cross-validation (OLS, random forest, GWR on identical folds)
    coords = dom[["x_c", "y_c"]].to_numpy()
    yy, XX = y.reshape(-1, 1), Xd.to_numpy()
    bw = int(Sel_BW(coords, yy, XX, kernel="bisquare", fixed=False, constant=True).search(criterion="AICc"))
    gwr = GWR(coords, yy, XX, bw, kernel="bisquare", fixed=False, constant=True).fit()
    ols_eq = GWR(coords, yy, XX, 1e9, kernel="gaussian", fixed=True, constant=True).fit()
    tf = gwr.filter_tvals()
    s.update(gwr_bw=bw, gwr_r2=float(gwr.R2), gwr_aicc=float(gwr.aicc), ols_aicc=float(ols_eq.aicc), gwr_enp=float(gwr.ENP),
             gwr_ndvi_median=float(np.median(gwr.params[:, 1])), gwr_ndvi_sig=float((tf[:, 1] != 0).mean()),
             gwr_built_median=float(np.median(gwr.params[:, 2])), gwr_built_sig=float((tf[:, 2] != 0).mean()))
    blocks = (dom["ix"] // 6).astype(int) * 10000 + (dom["iy"] // 6).astype(int)
    oof = {k: np.zeros(len(dom)) for k in ("ols", "rf", "gwr")}
    for tr, te in GroupKFold(n_splits=5).split(Xd, groups=blocks):
        A = np.column_stack([np.ones(len(tr)), XX[tr]])
        beta = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        oof["ols"][te] = np.column_stack([np.ones(len(te)), XX[te]]) @ beta
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.6, n_jobs=-1, random_state=0)
        oof["rf"][te] = rf.fit(XX[tr], y[tr]).predict(XX[te])
        model = GWR(coords[tr], yy[tr], XX[tr], bw, kernel="bisquare", fixed=False, constant=True)
        pred = model.predict(coords[te], XX[te], exog_scale=1.0, exog_resid=np.zeros((len(tr), 1)))
        oof["gwr"][te] = pred.predictions.ravel()
    for k, v in oof.items():
        s[f"cv_r2_{k}"], s[f"cv_rmse_{k}"] = r2(y, v), rmse(y, v)

    # Gi* hot spots (binary weights, FDR-adjusted)
    wb = knn_weights(dom)
    wb.transform = "B"
    z = np.asarray(G_Local(y, wb, transform="B", star=True, permutations=0).Zs)
    reject, q = fdr(2 * norm.sf(np.abs(z)))
    hot, cold = reject & (z > 0), reject & (z < 0)
    s.update(n_hot=int(hot.sum()), n_cold=int(cold.sum()))
    if hot.any() and cold.any():
        s.update(hot_lst=float(y[hot].mean()), cold_lst=float(y[cold].mean()), hot_crop=float(dom.loc[hot, "CROP_FRAC"].mean()),
                 hot_trees=float(dom.loc[hot, "TREE_FRAC"].mean()), cold_trees=float(dom.loc[cold, "TREE_FRAC"].mean()),
                 cold_built=float(dom.loc[cold, "BUILT_FRAC"].mean()), hot_built=float(dom.loc[hot, "BUILT_FRAC"].mean()))
    gi = pd.DataFrame(dict(composite=label, ix=dom["ix"], iy=dom["iy"], LST_C=y, z=z, hot=hot, cold=cold))

    # land cover means and block-bootstrap contrasts
    fr = dom[list(LC.values())].to_numpy()
    dominant, share = fr.argmax(axis=1), fr.max(axis=1)
    cls = np.where(share >= 0.5, dominant, -1)
    lc_rows = []
    for j, name in enumerate(LC):
        m = cls == j
        lc_rows.append(dict(composite=label, land_cover=name, n_cells=int(m.sum()),
                            lst_mean=float(y[m].mean()) if m.any() else np.nan,
                            ndvi_mean=float(dom.loc[m, "NDVI"].mean()) if m.any() else np.nan))
    blk = blocks.to_numpy()
    ublk = np.unique(blk)
    where_block = {b: np.where(blk == b)[0] for b in ublk}
    rng = np.random.default_rng(0)
    draws = {k: [] for k in CONTRASTS}
    for _ in range(2000):
        ids = np.concatenate([where_block[b] for b in rng.choice(ublk, len(ublk))])
        c_, yb = cls[ids], y[ids]
        for name, (a, b) in CONTRASTS.items():
            ma, mb = np.isin(c_, a), np.isin(c_, b)
            if ma.any() and mb.any():
                draws[name].append(yb[ma].mean() - yb[mb].mean())
    con_rows = []
    for name, (a, b) in CONTRASTS.items():
        if np.isin(cls, a).any() and np.isin(cls, b).any() and draws[name]:
            lo, hi = np.percentile(draws[name], [2.5, 97.5])
            con_rows.append(dict(composite=label, contrast=name, diff=float(y[np.isin(cls, a)].mean() - y[np.isin(cls, b)].mean()),
                                 ci_low=float(lo), ci_high=float(hi)))
    return s, con_rows, lc_rows, gi
