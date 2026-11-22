"""E4 묶음(재현 패턴 8개, +REV×S1)을 Ridge·GBRT·MLP로 학습해 예측 저장 → 앙상블 4개 비교용 (PANEL, OUT 환경변수)."""
import os
import sys; sys.path.insert(0, '.')
import pandas as pd, numpy as np
from src.stage2_panel import load_panel
from src.explore import add_tercile_terms, add_regime_terms, REPLICATED, YEARS
from src.screening import BASE, RANK, wf, _fit_predict
from src.pipeline import split_fold
from src.config import DEFAULT_CONFIG
from src.model import MLP_SEEDS
df=load_panel(os.environ.get('PANEL', 'panel.csv.gz'))
df,_=add_tercile_terms(df,REPLICATED); df,_=add_regime_terms(df)
B={'E4a':[f"{RANK}T_{x}__{z}" for x,z in REPLICATED]}
B['E4d']=B['E4a']+[f"{RANK}R_REV__S1"]
out=[]
for y in YEARS:
    for k,v in B.items():
        d=split_fold(df,wf(y),BASE+v,target='rank',config=DEFAULT_CONFIG)
        for m in ('ridge','gbrt','mlp'):
            p=_fit_predict(m,d,{},MLP_SEEDS)
            out.append(d['meta_valid'].assign(target=d['y_valid'].values,prediction=p,model=m,spec=k,year=y))
    print(y,flush=True)
pd.concat(out).to_csv(os.environ.get('OUT', 'bundle_preds.csv.gz'), index=False)
