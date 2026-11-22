import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = os.environ.get("FDI_DATA_RAW", str(ROOT / "data/raw"))
EXT = os.environ.get("FDI_EXTERNAL", str(ROOT / "data/external/standard"))
PANEL = os.environ.get("FDI_PANEL", str(ROOT / "outputs/panel/factor_panel_2001-2021.csv.gz"))
H1OUT = os.environ.get("FDI_H1_OUT", str(ROOT / "outputs/h1"))
OUT = Path(os.environ.get("FDI_OUT", str(ROOT / "outputs/experiments"))); OUT.mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
from src.data_loader import load_data
from src.ingest.standard import load_external
from src.pipeline import build_feature_table
from src.stage2_panel import load_panel
from src.interaction import wf_fold, _fit_predict, _ic, ensemble_ics, SIMPLICITY, RANK
from src.factors import FROZEN_FACTORS
from src.pipeline import split_fold
from src.model import MLP_SEEDS
from src.evaluation import calculate_monthly_ic, newey_west_tstat as nw
feat,_=build_feature_table(load_data(RAW),load_external(EXT),["MOM3_S","MOM6_S"],verbose=False)
feat=feat[feat.date>="2001-01"][["date","asset_id","f_rank_MOM3_S","f_rank_MOM6_S"]]
df=load_panel(PANEL).merge(feat,on=["date","asset_id"],how="left")
assert df["f_rank_MOM3_S"].notna().sum()>0
cols=[RANK+(f+"_S" if f in ("MOM3","MOM6") else f) for f in FROZEN_FACTORS]
preds=[]
for y in (2018,2019,2020,2021):
    d=split_fold(df,wf_fold(y),cols,target="rank")
    for m in ("ridge","gbrt","mlp"):
        p=_fit_predict(m,d,{},MLP_SEEDS)
        preds.append(d["meta_valid"].assign(target=d["y_valid"].values,prediction=p,model=m,year=y))
    print(y,"done",flush=True)
pr=pd.concat(preds,ignore_index=True); pr.to_csv(str(OUT / "skip_preds.csv.gz"),index=False)
ic=pd.concat([ensemble_ics(pr,"skip")]+[calculate_monthly_ic(g,min_assets=30).assign(spec="skip",model=m) for m,g in pr.groupby("model")])
ic.to_csv(str(OUT / "skip_monthly_ic.csv"),index=False)
base=pd.read_csv(H1OUT + "/ensemble_grid_monthly_ic.csv",dtype={"date":str}); base=base[(base.spec=="base")&(base.date>="2018-01")]
rows=[]
for m in SIMPLICITY:
    j=ic[ic.model==m][["date","ic"]].merge(base[base.model==m][["date","ic"]],on="date",suffixes=("_s","_b")); d_=j.ic_s-j.ic_b
    rows.append((m,round(j.ic_b.mean(),4),round(j.ic_s.mean(),4),round(d_.mean(),4),round(nw(d_.values,3),2)))
r=pd.DataFrame(rows,columns=["model","base16","skip16","diff","t"]); print(r.to_string(index=False)); r.to_csv(str(OUT / "skip_summary.csv"),index=False)
# single IC & corr with REV, 2018-2021
def sic(g,x,s=1):
    h=g[[x,"target"]].dropna(); return s*h[x].rank().corr(h["target"].rank())
E=df[(df.date>="2018-01")&df.target.notna()]
for x in ["f_rank_MOM3","f_rank_MOM6","f_rank_MOM3_S","f_rank_MOM6_S"]:
    v=E.groupby("date").apply(lambda g:sic(g,x)); c=E.groupby("date").apply(lambda g:g[x].corr(g.f_rank_REV,method="spearman"))
    print(x,"IC",round(v.mean(),4),"t",round(nw(v.dropna().values,3),2),"corr REV",round(c.mean(),2))
