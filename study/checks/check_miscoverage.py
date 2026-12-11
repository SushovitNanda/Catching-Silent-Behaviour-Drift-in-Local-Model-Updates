import sys; sys.path.insert(0,"experiments"); sys.path.insert(0,".")
import pandas as pd, numpy as np
from scipy import stats
from replay_audits import load
from common import SETS, WORK, DELTA, ALPHA
from beforeafter.core.cs import replay
R=pd.read_parquet(WORK/"audits"/"replays.parquet")
m=R.groupby(["before","after","order"]).miscovered.any().groupby(["before","after"]).mean().sort_values(ascending=False)
print(m.head(6)); print("P(X>=11|200,.05)",stats.binom.sf(10,200,.05))
M=10000
for (b,a) in m.index[:4]:
    B,A=load(b),load(a); A=A.loc[B.index]; d=A.s-B.s; out={}
    anym=np.zeros(M,bool)
    for k,s in enumerate(SETS):
        x=d[B.set==s].to_numpy(); rng=np.random.default_rng([991,k])
        mis=[]; wr=0
        for c in range(M//500):
            r=replay(x[np.argsort(rng.random((500,len(x))),axis=1)],ALPHA/9,DELTA,truth=x.mean()); mis.append(r["miscovered"])
        mis=np.concatenate(mis); anym|=mis; out[s]=round(mis.mean(),4)
    print(a,"any:",anym.mean(),out,flush=True)
