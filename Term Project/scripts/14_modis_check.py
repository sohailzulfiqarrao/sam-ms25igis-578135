"""Independent check: Landsat LST aggregated to 1 km against MODIS Terra (MOD11A1) daily 1 km daytime LST.

Dates: every date used in the 2025 composites and in the 2026 pre-monsoon composite (needs the Landsat windows
cached by 13_multi_season.py, so run that first with the same SAM_CACHE).
Outputs: outputs/tables/multi/modis_check_dates.csv, modis_check_cells.csv, modis_check_summary.json
"""
import os
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):       # a PostgreSQL install can leave these pointing at an incompatible database
    os.environ.pop(_var, None)

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import planetary_computer as pc  # noqa: E402
from rasterio.transform import Affine  # noqa: E402

import pipeline as P  # noqa: E402
from common import TAB, save_json  # noqa: E402

OUT = TAB / "multi"
MIN_LANDSAT_SHARE = 0.8          # share of a 1 km cell that must have valid Landsat LST
LON0 = 73.1                      # for local solar time


def modis_item(day):
    s = P.catalog().search(collections=["modis-11A1-061"], bbox=P.BBOX, datetime=f"{day}T00:00:00Z/{day}T23:59:59Z")
    for it in s.items():
        if it.id.startswith("MOD11A1"):
            return it
    return None


def main():
    scenes = pd.read_csv(OUT / "composites_scenes.csv")
    keep = scenes["used"] & (scenes["composite"].str.startswith("2025_") | (scenes["composite"] == "2026_pre-monsoon"))
    dates = sorted(scenes.loc[keep, "date"].unique())
    print(len(dates), "Landsat dates to compare", flush=True)

    T, w, h = P.master_grid()
    static, inside = P.load_static()
    x0, y1 = T.c, T.f
    x1, y0 = T.c + w * P.RES, T.f - h * P.RES
    left, right = math.floor(x0 / 1000) * 1000, math.ceil(x1 / 1000) * 1000
    bottom, top = math.floor(y0 / 1000) * 1000, math.ceil(y1 / 1000) * 1000
    w1, h1 = (right - left) // 1000, (top - bottom) // 1000
    T1 = Affine(1000, 0, left, 0, -1000, top)
    rows_, cols_ = np.indices((h, w))
    px = T.c + (cols_ + 0.5) * T.a
    py = T.f + (rows_ + 0.5) * T.e
    cell = (np.floor((py[inside] - bottom) / 1000).astype(int)) * 100000 + np.floor((px[inside] - left) / 1000).astype(int)
    uniq, inv = np.unique(cell, return_inverse=True)
    n_in = np.bincount(inv)                                      # inside-AOI pixels per 1 km cell

    per_date, cells = [], []
    for d in dates:
        its_by = P.find_items(f"{d}T00:00:00Z", f"{d}T23:59:59Z")
        its = its_by.get(d)
        mi = modis_item(d)
        if not its or mi is None:
            print(f"  {d}: missing Landsat or MODIS item", flush=True)
            continue
        items = list(its)
        qa = P.fetch_cached(P.landsat_jobs(items, ["qa_pixel", "qa_radsat", "qa"], T, w, h))
        data = P.fetch_cached(P.landsat_jobs(items, ["lwir11", "green", "red", "nir08", "swir16"], T, w, h))
        lst = P.date_mosaic(items, data, qa, h, w)[0]
        v = lst[inside]
        ok = ~np.isnan(v)
        cnt = np.bincount(inv, weights=ok.astype(float), minlength=len(uniq))
        tot = np.bincount(inv, weights=np.where(ok, v, 0.0), minlength=len(uniq))
        with np.errstate(invalid="ignore", divide="ignore"):
            land = tot / cnt
        good_land = (cnt / n_in >= MIN_LANDSAT_SHARE) & (n_in >= 800)
        # MODIS Terra on the same 1 km UTM grid (nearest neighbour)
        href = lambda k: pc.sign(mi.assets[k].href)
        m_lst = P.read_window(href("LST_Day_1km"), T1, w1, h1).astype(float)
        m_qc = P.read_window(href("QC_Day"), T1, w1, h1, nodata=255, src_nodata=254)   # 0 = good quality, not nodata
        m_vt = P.read_window(href("Day_view_time"), T1, w1, h1, nodata=255).astype(float)
        iy_, ix_ = np.divmod(uniq, 100000)                       # uniq = iy * 100000 + ix (counted from the bottom)
        r_ = (h1 - 1) - iy_                                      # raster row of the cell (row 0 is the top)
        m_val = np.where(m_lst[r_, ix_] > 0, m_lst[r_, ix_] * 0.02 - 273.15, np.nan)
        m_good = ((m_qc[r_, ix_].astype(int) & 3) == 0)
        view = np.where(m_vt[r_, ix_] < 250, m_vt[r_, ix_] * 0.1, np.nan)
        sel = good_land & m_good & ~np.isnan(m_val) & ~np.isnan(land)
        if sel.sum() < 15:
            print(f"  {d}: only {int(sel.sum())} comparable cells; skipped", flush=True)
            continue
        a, b = land[sel], m_val[sel]
        slope = float(np.polyfit(b, a, 1)[0])
        l_time = (items[0].datetime.hour + items[0].datetime.minute / 60 + LON0 / 15) % 24
        per_date.append(dict(date=d, n_cells=int(sel.sum()), r=float(np.corrcoef(a, b)[0, 1]), bias=float(np.mean(a - b)),
                             rmse=float(np.sqrt(np.mean((a - b) ** 2))), slope=slope, landsat_mean=float(a.mean()),
                             modis_mean=float(b.mean()), landsat_local_time=round(l_time, 2),
                             modis_local_time=round(float(np.nanmean(view[sel])), 2) if np.isfinite(view[sel]).any() else np.nan))
        cells.append(pd.DataFrame(dict(date=d, landsat=a, modis=b)))
        print(f"  {d}: {int(sel.sum()):3d} cells | r {per_date[-1]['r']:.2f} | bias {per_date[-1]['bias']:+.2f} | "
              f"RMSE {per_date[-1]['rmse']:.2f}", flush=True)

    pd.DataFrame(per_date).to_csv(OUT / "modis_check_dates.csv", index=False)
    allc = pd.concat(cells, ignore_index=True)
    allc.to_csv(OUT / "modis_check_cells.csv", index=False)
    a, b = allc["landsat"].to_numpy(), allc["modis"].to_numpy()
    dd = pd.DataFrame(per_date)
    summ = dict(n_dates=len(dd), n_pairs=len(allc), r_pooled=float(np.corrcoef(a, b)[0, 1]), bias=float(np.mean(a - b)),
                rmse=float(np.sqrt(np.mean((a - b) ** 2))), slope=float(np.polyfit(b, a, 1)[0]),
                r_median_by_date=float(dd["r"].median()), bias_median_by_date=float(dd["bias"].median()),
                landsat_time_mean=float(dd["landsat_local_time"].mean()), modis_time_mean=float(dd["modis_local_time"].mean()))
    save_json(summ, "multi/modis_check_summary.json")
    print("\nPooled:", summ, flush=True)


if __name__ == "__main__":
    main()
