import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = os.environ.get("FDI_DATA_RAW", str(ROOT / "data/raw"))
EXT = os.environ.get("FDI_EXTERNAL", str(ROOT / "data/external/standard"))
PANEL = os.environ.get("FDI_PANEL", str(ROOT / "outputs/panel/factor_panel_2001-2021.csv.gz"))
H1OUT = os.environ.get("FDI_H1_OUT", str(ROOT / "outputs/h1"))
OUT = Path(os.environ.get("FDI_OUT", str(ROOT / "outputs/experiments"))); OUT.mkdir(parents=True, exist_ok=True)
import sys, json, warnings
import pandas as pd
from src.data_loader import load_data
from src.ingest.standard import load_external
from src.audit import leak_check
from src.factors import FROZEN_FACTORS
panel = load_data(RAW, include_test=False)
ext = load_external(EXT, include_test=False)
res = {}
for T in ("2017-12", "2018-12", "2019-12", "2020-12"):
    r = leak_check(panel, ext, T, list(FROZEN_FACTORS))
    res[T] = r
    bad = [f for f, v in r.items() if not v["unchanged_up_to_T"]]
    nochg = [f for f, v in r.items() if not v["changed_after_T"]]
    print(T, "과거값 바뀐 팩터:", bad, "| 이후값 안 바뀐 팩터:", nochg, flush=True)
json.dump(res, open(str(OUT / "factor_leak.json"), "w"), ensure_ascii=False, indent=1)
