"""Run the analysis for every requested season and year.

Composites: all five seasons of 2025 and 2024, and the pre-monsoon (May-June) of 2026 and 2023-2016.
Seasons: winter = Dec (previous year) to Feb, spring = Mar-Apr, pre-monsoon = May-Jun, monsoon = Jul-Sep,
post-monsoon = Oct-Nov. Results are appended to outputs/tables/multi/ so an interrupted run can be resumed.

Usage: python 13_multi_season.py [--only LABEL ...] [--out SUBFOLDER]
Set SAM_CACHE to a folder with several GB free (the raw Landsat windows are cached there).
"""
import argparse
import calendar
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402

import pipeline as P  # noqa: E402
from common import TAB  # noqa: E402


def window(year, season):
    if season == "winter":
        feb = 29 if calendar.isleap(year) else 28
        return f"{year - 1}-12-01T00:00:00Z", f"{year}-02-{feb}T23:59:59Z"
    spans = {"spring": ("03-01", "04-30"), "pre-monsoon": ("05-01", "06-30"), "monsoon": ("07-01", "09-30"),
             "post-monsoon": ("10-01", "11-30")}
    a, b = spans[season]
    return f"{year}-{a}T00:00:00Z", f"{year}-{b}T23:59:59Z"


SEASONS = ["winter", "spring", "pre-monsoon", "monsoon", "post-monsoon"]
COMPOSITES = [("2026_pre-monsoon", window(2026, "pre-monsoon"))]
COMPOSITES += [(f"{y}_{s}", window(y, s)) for y in (2025, 2024) for s in SEASONS]
COMPOSITES += [(f"{y}_pre-monsoon", window(y, "pre-monsoon")) for y in range(2023, 2015, -1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out_dir = TAB / "multi" / args.out
    (out_dir / "cells").mkdir(parents=True, exist_ok=True)

    def append(df, name):
        path = out_dir / name
        if path.exists():
            df = pd.concat([pd.read_csv(path), df], ignore_index=True)
        df.to_csv(path, index=False)

    summary_path = out_dir / "composites_summary.csv"
    done = set()
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        done = set(old.loc[old["status"].astype(str).str.startswith(("ok", "insufficient")), "composite"])

    T, w, h = P.master_grid()
    static, inside = P.load_static()
    print(f"Grid {w} x {h}; {len(COMPOSITES)} composites planned; cache: {P.CACHE}", flush=True)

    for label, (start, end) in COMPOSITES:
        if args.only and label not in args.only:
            continue
        if label in done:
            print(f"[skip] {label} already done", flush=True)
            continue
        t0 = time.time()
        print(f"\n=== {label}  ({start[:10]} to {end[:10]})", flush=True)
        try:
            by_date = P.find_items(start, end)
            if not by_date:
                append(pd.DataFrame([dict(composite=label, status="insufficient dates (no scenes)", n_dates=0)]), "composites_summary.csv")
                continue
            table, qa = P.screen_dates(by_date, T, w, h, inside)
            chosen = P.choose_dates(table)
            table["composite"], table["used"] = label, table["date"].isin(chosen)
            append(table, "composites_scenes.csv")
            print(f"  {len(table)} dates screened, {len(chosen)} used: {chosen}", flush=True)
            if len(chosen) < P.MIN_DATES:
                append(pd.DataFrame([dict(composite=label, status=f"insufficient dates ({len(chosen)})", n_dates=len(chosen))]),
                       "composites_summary.csv")
                continue
            layers = P.composite(chosen, by_date, qa, T, w, h)
            cells, n_touch = P.make_cells(layers, static, inside, T)
            cells.assign(composite=label).to_csv(out_dir / "cells" / f"cells_{label}.csv", index=False)
            s, con, lc, gi = P.analyse(cells, label)
            s["n_dates"], s["dates"] = len(chosen), " ".join(chosen)
            append(pd.DataFrame([s]), "composites_summary.csv")
            append(pd.DataFrame(con), "composites_contrasts.csv")
            append(pd.DataFrame(lc), "composites_landcover.csv")
            append(gi, "composites_gistar.csv")
            c0 = next((c for c in con if c["contrast"] == "Built-up - Cropland"), None)
            print(f"  cells {s['n_primary']} | LST {s['lst_mean']:.1f} C | OLS R2 {s['ols_r2']:.2f} | NDVI b {s['ols_b_NDVI']:.2f} | "
                  f"built b {s['ols_b_BUILT_FRAC']:.2f} | CV R2 gwr/rf/ols {s['cv_r2_gwr']:.2f}/{s['cv_r2_rf']:.2f}/{s['cv_r2_ols']:.2f}"
                  + (f" | built-crop {c0['diff']:+.2f}" if c0 else "") + f"  [{time.time() - t0:.0f} s]", flush=True)
        except Exception as exc:
            traceback.print_exc()
            append(pd.DataFrame([dict(composite=label, status=f"error: {str(exc)[:80]}")]), "composites_summary.csv")
    print("\nAll requested composites processed.", flush=True)


if __name__ == "__main__":
    main()
