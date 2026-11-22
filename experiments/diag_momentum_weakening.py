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
from src.evaluation import newey_west_tstat as nw
P=pd.read_csv(PANEL,dtype={"asset_id":str})
P=P[P.ret_t.notna()].copy()
P["period"]=np.where(P.date<="2015-05","pre",np.where(P.date>="2015-07","post","x"))
P=P[P.period!="x"]
# limit-hit frequency over t-12..t-2 months (same window as MOM12-2)
D=pd.read_csv(EXT + "/daily.csv",dtype={"asset_id":str},usecols=["date","asset_id","upper_hit","lower_hit","volume"])
D["m"]=D.date.str[:7]; D["hit"]=(D.upper_hit.astype(str)=="True")|(D.lower_hit.astype(str)=="True")
H=D.groupby(["asset_id","m"]).hit.sum().rename("hits").reset_index()
H["mp"]=pd.PeriodIndex(H.m,freq="M")
H=H.sort_values(["asset_id","mp"])
# rolling sum over months t-12..t-2 relative to target month t => window of 11 months ending at t-2
H["roll"]=H.groupby("asset_id").hits.transform(lambda s:s.rolling(11,min_periods=8).sum())
H["t"]=(H.mp+2).astype(str)
P=P.merge(H[["asset_id","t","roll"]].rename(columns={"t":"date","roll":"lim_hits"}),on=["asset_id","date"],how="left")
# market (VW by lagged mcap = exp(SIZE)) 
P["w"]=np.exp(P.f_raw_SIZE)
mkt=P.groupby("date").apply(lambda g:np.average(g.ret_t,weights=g.w.fillna(0)+1e-12)).rename("mkt")
mk=mkt.to_frame(); mk["mkt12"]=(1+mk.mkt).rolling(12).apply(np.prod,raw=True).shift(1)-1  # past 12m excl t... t-12..t-1
P=P.merge(mk,left_on="date",right_index=True)
def ic(g,x):
    h=g[[x,"ret_t"]].dropna()
    return h[x].rank().corr(h.ret_t.rank()) if len(h)>=30 else np.nan
out={}
for f in ["f_raw_MOM12_2","f_raw_MOM12_6"]:
    s=P.groupby("date").apply(lambda g:ic(g,f)).rename("ic").to_frame().join(mk)
    s["y"]=s.index.str[:4]; out[f]=s
    print(f,"연도별 IC"); print(s.groupby("y").ic.mean().round(3).to_dict())
    for per,(a,b) in {"pre":("2001-01","2015-05"),"post":("2015-07","2021-12")}.items():
        z=s[(s.index>=a)&(s.index<=b)]
        bear=z[z.mkt12<0]; bull=z[z.mkt12>=0]
        up=z[z.mkt>0]; dn=z[z.mkt<=0]
        print(f" {per}: 전체 {z.ic.mean():.3f}(t {nw(z.ic.dropna().values,3):.2f}) | 직전12개월 하락장 {bear.ic.mean():.3f} (n {len(bear)}) 상승장 {bull.ic.mean():.3f} (n {len(bull)}) | 당월 상승 {up.ic.mean():.3f} 하락 {dn.ic.mean():.3f}")
# decile decomposition for MOM12_2: top/bottom decile mean excess return vs month median
def dec(g,x="f_raw_MOM12_2"):
    h=g[[x,"ret_t"]].dropna()
    if len(h)<100: return pd.Series({"win":np.nan,"lose":np.nan})
    q=pd.qcut(h[x].rank(method="first"),10,labels=False); med=h.ret_t.mean()
    return pd.Series({"win":h.ret_t[q==9].mean()-med,"lose":h.ret_t[q==0].mean()-med})
dd=P.groupby(["period","date"]).apply(dec).groupby("period").mean()*100
print("MOM12-2 상위·하위 10% 다음 달 초과수익률(%p, 월평균 대비)"); print(dd.round(2))
# conditional by tercile (size, turnover, limit hits, IVOL)
for z in ["f_raw_SIZE","f_raw_TURNOVER","lim_hits","f_raw_IVOL"]:
    r=[]
    for per in ["pre","post"]:
        Q=P[P.period==per].copy()
        Q["q"]=Q.groupby("date")[z].transform(lambda s:pd.qcut(s.rank(method="first"),3,labels=False) if s.notna().sum()>=90 else np.nan)
        for q in (0,1,2):
            s=Q[Q.q==q].groupby("date").apply(lambda g:ic(g,"f_raw_MOM12_2"))
            r.append((per,q,round(s.mean(),3),round(nw(s.dropna().values,3),2)))
    print(z,"3분위별 MOM12-2 IC (0=하위,2=상위):",r)
print("한도 도달일(직전 11개월) 평균:",P.groupby("period").lim_hits.mean().round(2).to_dict(),"0인 비율:",P.groupby("period").lim_hits.apply(lambda s:(s==0).mean()).round(2).to_dict())
