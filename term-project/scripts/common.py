"""Shared settings and helpers for the modelling scripts."""
import os
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_var, None)

import json
from pathlib import Path

import numpy as np
import pandas as pd
from libpysal.weights import KNN
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
for _d in (TAB, FIG):
    _d.mkdir(parents=True, exist_ok=True)

CELL = 500
Y = "LST_C"
PREDICTORS = ["NDVI", "BUILT_FRAC", "MNDWI", "ELEV", "SLOPE"]
# Effects are reported per this step (e.g. per +0.1 NDVI, per +100 m elevation)
STEP = {"NDVI": 0.1, "BUILT_FRAC": 0.1, "MNDWI": 0.1, "ELEV": 100.0, "SLOPE": 1.0, "NDBI": 0.1}
LABEL = {"NDVI": "NDVI (+0.1)", "BUILT_FRAC": "Built-up fraction (+0.1)", "MNDWI": "MNDWI (+0.1)",
         "ELEV": "Elevation (+100 m)", "SLOPE": "Slope (+1 deg)", "NDBI": "NDBI (+0.1)"}
MAX_SLOPE = 10.0                 # primary analysis domain: cells with mean slope <= 10 degrees
K_NEIGHBOURS = 8


def load_cells():
    cells = pd.read_csv(DATA / "grid500.csv")
    cells["primary"] = cells["SLOPE"] <= MAX_SLOPE
    return cells


def design(df, cols=None):
    """Predictors rescaled so each coefficient is the effect of one STEP."""
    cols = cols or PREDICTORS
    return df[cols] / pd.Series({c: STEP[c] for c in cols})


def knn_weights(df, k=K_NEIGHBOURS):
    w = KNN.from_array(df[["x_c", "y_c"]].to_numpy(), k=k)
    w.transform = "R"
    return w


def fdr(p, alpha=0.05):
    """Benjamini-Hochberg: returns (reject, adjusted p)."""
    reject, adj, _, _ = multipletests(p, alpha=alpha, method="fdr_bh")
    return reject, adj


class Canvas:
    """Paints per-cell values onto a regular 500 m raster for plotting."""

    def __init__(self, cells):
        ix_min, ix_max = int(cells["ix"].min()), int(cells["ix"].max())
        iy_min, iy_max = int(cells["iy"].min()), int(cells["iy"].max())
        self.ix0, self.iy1 = ix_min, iy_max
        self.shape = (iy_max - iy_min + 1, ix_max - ix_min + 1)
        self.extent = (ix_min * CELL, (ix_max + 1) * CELL, iy_min * CELL, (iy_max + 1) * CELL)

    def paint(self, sub, values):
        arr = np.full(self.shape, np.nan)
        arr[self.iy1 - sub["iy"].to_numpy(), sub["ix"].to_numpy() - self.ix0] = np.asarray(values, float)
        return arr


def jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_json(obj, name):
    (TAB / name).write_text(json.dumps(obj, indent=2, default=jsonable), encoding="utf-8")
