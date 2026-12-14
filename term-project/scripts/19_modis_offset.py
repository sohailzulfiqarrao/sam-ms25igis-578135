"""Why is Landsat 7.5 deg C warmer than MODIS Terra? Splits the offset into candidate causes.

Per 1 km cell and date (the 16 dates of script 14) it computes, from the Landsat Collection 2 Level-2 auxiliary bands:
  ST       the published surface temperature (as used in the paper),
  ST_calc  the same retrieval recomputed from TRAD, URAD, DRAD, ATRAN and EMIS (a check that the formula is right),
  BT       at-sensor brightness temperature (no atmospheric or emissivity correction),
  ST_alt   the retrieval with the MODIS band-31 emissivity instead of the Landsat emissivity,
together with MODIS LST, emissivity (bands 31 and 32), view time and view angle, and cell covariates.
Needs the Landsat windows cached by 13/14 (SAM_CACHE) and network access to the Planetary Computer.

Outputs: outputs/tables/multi/modis_offset_cells.csv, modis_offset_dates.csv, modis_offset_summary.json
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
from common import TAB  # noqa: E402

OUT = TAB / "multi"
MIN_LANDSAT_SHARE = 0.8
LON0 = 73.1
K12 = {"landsat-8": (774.8853, 1321.0789), "landsat-9": (799.0284, 1329.2405)}        # band 10 constants (K1, K2)
AUX = ["lwir11", "trad", "urad", "drad", "atran", "emis", "red", "nir08"]


def modis_item(day):
    s = P.catalog().search(collections=["modis-11A1-061"], bbox=P.BBOX, datetime=f"{day}T00:00:00Z/{day}T23:59:59Z")
    for it in s.items():
        if it.id.startswith("MOD11A1"):                                                # Terra only
            return it
    return None


def inv_planck(L, k1, k2):
    with np.errstate(divide="ignore", invalid="ignore"):
        return k2 / np.log(k1 / L + 1.0)


def retrieve(trad, urad, drad, atran, emis, k1, k2):
    """Single-channel surface temperature (K) from the Level-2 auxiliary bands."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ls = ((trad - urad) / atran - (1.0 - emis) * drad) / emis
    return inv_planck(ls, k1, k2)


def main():
    dates = sorted(pd.read_csv(OUT / "modis_check_dates.csv")["date"].tolist())
    T, w, h = P.master_grid()
    static, inside = P.load_static()
    x0, y1 = T.c, T.f
    left, right = math.floor(x0 / 1000) * 1000, math.ceil((x0 + w * P.RES) / 1000) * 1000
    bottom, top = math.floor((y1 - h * P.RES) / 1000) * 1000, math.ceil(y1 / 1000) * 1000
    w1, h1 = (right - left) // 1000, (top - bottom) // 1000
    T1 = Affine(1000, 0, left, 0, -1000, top)
    rows_, cols_ = np.indices((h, w))
    px, py = T.c + (cols_ + 0.5) * T.a, T.f + (rows_ + 0.5) * T.e
    cell = (np.floor((py[inside] - bottom) / 1000).astype(int)) * 100000 + np.floor((px[inside] - left) / 1000).astype(int)
    uniq, inv = np.unique(cell, return_inverse=True)
    n_in = np.bincount(inv)
    iy_, ix_ = np.divmod(uniq, 100000)
    r_ = (h1 - 1) - iy_
    stat_cell = {}
    for name in ("BUILT_FRAC", "CROP_FRAC", "BARE_FRAC", "TREE_FRAC", "ELEV"):
        v = static[name][inside]
        stat_cell[name] = np.bincount(inv, weights=np.nan_to_num(v), minlength=len(uniq)) / n_in

    def cmean(v, ok):
        cnt = np.bincount(inv, weights=ok.astype(float), minlength=len(uniq))
        tot = np.bincount(inv, weights=np.where(ok, v, 0.0), minlength=len(uniq))
        with np.errstate(invalid="ignore", divide="ignore"):
            return tot / cnt, cnt

    all_rows, per_date = [], []
    for d in dates:
        its = P.find_items(f"{d}T00:00:00Z", f"{d}T23:59:59Z").get(d)
        mi = modis_item(d)
        if not its or mi is None:
            print(f"  {d}: missing item", flush=True)
            continue
        items = list(its)
        qa = P.fetch_cached(P.landsat_jobs(items, ["qa_pixel", "qa_radsat", "qa"], T, w, h))
        data = P.fetch_cached(P.landsat_jobs(items, AUX, T, w, h))
        shape = (h, w)
        st, stc, bt, nd_ = (np.full(shape, np.nan) for _ in range(4))
        eps = np.full(shape, np.nan)
        trad_m, urad_m, drad_m, atran_m, stqa_m = (np.full(shape, np.nan) for _ in range(5))
        for it in items:
            g = {k: data.get(f"{it.id}_{k}") for k in AUX}
            if any(v is None for v in g.values()):
                continue
            clear = P.clear_mask(qa[f"{it.id}_qa_pixel"], qa[f"{it.id}_qa_radsat"], qa[f"{it.id}_qa"]) & (g["lwir11"] > 0)
            aux_ok = np.ones(shape, bool)
            for k in ("trad", "urad", "drad", "atran", "emis"):
                aux_ok &= g[k] != -9999
            aux_ok &= (g["atran"] > 0) & (g["emis"] > 0)
            ok = clear & aux_ok & np.isnan(st)
            k1, k2 = K12[it.properties["platform"]]
            tr, ur, dr = (g[k].astype("float64") * 0.001 for k in ("trad", "urad", "drad"))
            at, em = g["atran"].astype("float64") * 1e-4, g["emis"].astype("float64") * 1e-4
            st[ok] = (g["lwir11"].astype("float64") * 0.00341802 + 149.0)[ok]
            stc[ok] = retrieve(tr, ur, dr, at, em, k1, k2)[ok]
            bt[ok] = inv_planck(tr, k1, k2)[ok]
            eps[ok] = em[ok]
            trad_m[ok], urad_m[ok], drad_m[ok], atran_m[ok] = tr[ok], ur[ok], dr[ok], at[ok]
            stqa_m[ok] = (qa[f"{it.id}_qa"].astype("float64") * 0.01)[ok]            # ST uncertainty in K
            red = g["red"].astype("float64") * 0.0000275 - 0.2
            nir = g["nir08"].astype("float64") * 0.0000275 - 0.2
            with np.errstate(invalid="ignore", divide="ignore"):
                nd_[ok] = ((nir - red) / (nir + red))[ok]
        # MODIS on the 30 m grid (emissivity) and on the 1 km grid (LST, quality, time, angle)
        href = lambda k: pc.sign(mi.assets[k].href)
        e31 = P.read_window(href("Emis_31"), T, w, h).astype(float)
        e32 = P.read_window(href("Emis_32"), T, w, h).astype(float)
        e31 = np.where(e31 > 0, 0.49 + 0.002 * e31, np.nan)
        e32 = np.where(e32 > 0, 0.49 + 0.002 * e32, np.nan)
        k1, k2 = K12[items[0].properties["platform"]]
        st_alt = retrieve(trad_m, urad_m, drad_m, atran_m, e31, k1, k2)
        ok_px = ~np.isnan(st) & ~np.isnan(stc) & ~np.isnan(st_alt) & np.isfinite(bt)
        ok_v = ok_px[inside]
        cells = {}
        for name, arr in (("st", st - 273.15 + 273.15), ("st_calc", stc), ("bt", bt), ("st_alt", st_alt), ("eps_l", eps), ("e31", e31), ("e32", e32), ("ndvi", nd_), ("atran", atran_m), ("urad", urad_m), ("drad", drad_m), ("trad", trad_m), ("stqa", stqa_m)):
            cells[name], cnt = cmean(arr[inside], ok_v)
        for name in ("st", "st_calc", "bt", "st_alt"):
            cells[name] = cells[name] - 273.15
        good_land = (cnt / n_in >= MIN_LANDSAT_SHARE) & (n_in >= 800)
        m_lst = P.read_window(href("LST_Day_1km"), T1, w1, h1).astype(float)
        m_qc = P.read_window(href("QC_Day"), T1, w1, h1, nodata=255, src_nodata=254)
        m_vt = P.read_window(href("Day_view_time"), T1, w1, h1, nodata=255).astype(float)
        m_va = P.read_window(href("Day_view_angl"), T1, w1, h1, nodata=255).astype(float)
        m_val = np.where(m_lst[r_, ix_] > 0, m_lst[r_, ix_] * 0.02 - 273.15, np.nan)
        m_good = (m_qc[r_, ix_].astype(int) & 3) == 0
        vt = np.where(m_vt[r_, ix_] < 250, m_vt[r_, ix_] * 0.1, np.nan)
        va = np.where(m_va[r_, ix_] < 250, m_va[r_, ix_] - 65.0, np.nan)
        sel = good_land & m_good & ~np.isnan(m_val) & ~np.isnan(cells["st"])
        if sel.sum() < 15:
            print(f"  {d}: only {int(sel.sum())} comparable cells; skipped", flush=True)
            continue
        lt = (items[0].datetime.hour + items[0].datetime.minute / 60 + LON0 / 15) % 24
        df = pd.DataFrame({k: v[sel] for k, v in cells.items()})
        df["modis"], df["view_time"], df["view_angle"] = m_val[sel], vt[sel], va[sel]
        for name, arr in stat_cell.items():
            df[name.lower()] = arr[sel]
        df.insert(0, "date", d)
        df.insert(1, "landsat_time", round(lt, 2))
        df.insert(2, "platform", items[0].properties["platform"])
        df.insert(3, "ix", ix_[sel]), df.insert(4, "iy", iy_[sel])
        all_rows.append(df)
        b = df["st"] - df["modis"]
        per_date.append(dict(date=d, n_cells=int(sel.sum()), bias=float(b.mean()), bias_bt=float((df["bt"] - df["modis"]).mean()),
                             bias_alt=float((df["st_alt"] - df["modis"]).mean()), st_minus_bt=float((df["st"] - df["bt"]).mean()),
                             emis_effect=float((df["st"] - df["st_alt"]).mean()), calc_check=float((df["st_calc"] - df["st"]).mean()),
                             eps_landsat=float(df["eps_l"].mean()), emis31=float(df["e31"].mean()), emis32=float(df["e32"].mean()),
                             landsat_time=round(lt, 2), view_time=float(np.nanmean(df["view_time"])), view_angle=float(np.nanmean(np.abs(df["view_angle"]))),
                             landsat_mean=float(df["st"].mean()), modis_mean=float(df["modis"].mean())))
        p = per_date[-1]
        print(f"  {d}: {p['n_cells']:4d} cells | bias {p['bias']:+.2f} | BT-MODIS {p['bias_bt']:+.2f} | ST-BT {p['st_minus_bt']:+.2f} | "
              f"emis effect {p['emis_effect']:+.2f} | eps L {p['eps_landsat']:.3f} M31 {p['emis31']:.3f} | check {p['calc_check']:+.3f}", flush=True)
    pd.concat(all_rows, ignore_index=True).to_csv(OUT / "modis_offset_cells.csv", index=False)
    pd.DataFrame(per_date).to_csv(OUT / "modis_offset_dates.csv", index=False)
    print("saved", len(all_rows), "dates", flush=True)


if __name__ == "__main__":
    main()
