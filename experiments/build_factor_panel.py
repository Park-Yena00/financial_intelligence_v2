import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = os.environ.get("FDI_DATA_RAW", str(ROOT / "data/raw"))
EXT = os.environ.get("FDI_EXTERNAL", str(ROOT / "data/external/standard"))
PANEL = os.environ.get("FDI_PANEL", str(ROOT / "outputs/panel/factor_panel_2001-2021.csv.gz"))
H1OUT = os.environ.get("FDI_H1_OUT", str(ROOT / "outputs/h1"))
OUT = Path(os.environ.get("FDI_OUT", str(ROOT / "outputs/experiments"))); OUT.mkdir(parents=True, exist_ok=True)
import sys, pandas as pd
from src.data_loader import load_data
from src.ingest.standard import load_external
from src.pipeline import build_feature_table
from src.factors import FROZEN_FACTORS
panel = load_data(RAW, include_test=False)
ext = load_external(EXT, include_test=False)
feat, info = build_feature_table(panel, ext, list(FROZEN_FACTORS), verbose=True)
assert feat["date"].max() <= "2021-12"
f = list(FROZEN_FACTORS)
cols = ["date", "asset_id", "target"] + [f"f_raw_{x}" for x in f] + [f"f_rank_{x}" for x in f]
out = feat[feat["date"] >= "2001-01"][cols].rename(columns={"target": "ret_t"})
print(out.shape, out.date.min(), out.date.max())
Path(PANEL).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(PANEL, index=False)
print(out.isna().mean().round(3).to_dict())
