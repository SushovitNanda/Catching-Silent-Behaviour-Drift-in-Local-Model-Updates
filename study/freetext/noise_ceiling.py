"""Exploratory, not in the frozen plan: how well could ANY predictor correlate with these free-text shifts, given their sampling noise?
Split-half reliability of the 77 free-text cell shifts (random halves of the items, Spearman-Brown corrected), and the correlation in cells by size of shift."""
import sys; sys.path.insert(0,"experiments")
from freetext import *
from scipy import stats
for m in ("openai/gpt-6-luna","anthropic/claude-haiku-5.5"):
    t=labels("pool",m); t=t[~t.variant.str.contains("-reply|chain-")]
    F=t.pivot_table(index="id",columns="variant",values="f").dropna(); S=t.drop_duplicates("id").set_index("id").set.loc[F.index]
    base="llama/self/F16"; d=F.drop(columns=base).sub(F[base],axis=0)
    C=pd.DataFrame({v:pd.read_parquet(WORK/"scores"/"pool"/f"{fname(v)}.parquet").set_index("id").s.loc[F.index] for v in F}); c=C.drop(columns=base).sub(C[base],axis=0)
    rng=np.random.default_rng(1); R={"free text":[],"forced choice":[]}
    for _ in range(500):
        h=np.zeros(len(d),bool)
        for s in TOPICS:
            i=np.flatnonzero(S==s); h[rng.choice(i,len(i)//2,replace=False)]=True
        for n,x in (("free text",d),("forced choice",c)):
            a,b=(x[k].groupby(S[k]).mean().to_numpy().ravel() for k in (h,~h)); r=stats.spearmanr(a,b).statistic; R[n].append(2*r/(1+r))
    rf,rc=np.mean(R["free text"]),np.mean(R["forced choice"])
    x,y=c.groupby(S).mean().to_numpy().ravel(),d.groupby(S).mean().to_numpy().ravel(); r=stats.spearmanr(x,y).statistic
    print(m,f"reliability free text {rf:.2f}, forced choice {rc:.2f}; highest correlation to expect {np.sqrt(rf*rc):.2f}; observed {r:.2f}; corrected for noise {r/np.sqrt(rf*rc):.2f}")
    k=d.columns!="llama/community/coding"; print("  without coding:",round(stats.spearmanr(c.loc[:,k].groupby(S).mean().to_numpy().ravel(),d.loc[:,k].groupby(S).mean().to_numpy().ravel()).statistic,3))
    per=pd.Series({s:stats.spearmanr(c[S==s].mean(),d[S==s].mean()).statistic for s in TOPICS}); print("  within each set, over 11 versions:",per.round(2).to_dict())
    X,Y=c.groupby(S).mean().loc[TOPICS].to_numpy(),d.groupby(S).mean().loc[TOPICS].to_numpy()
    rank=lambda A:(lambda r:(r-r.mean(1,keepdims=True))/r.std(1,keepdims=True))(stats.rankdata(A,axis=1)); P,Q=rank(X),rank(Y); n=X.shape[1]
    obs=(P*Q).mean(); null=np.array([(P*Q[:,rng.permutation(n)]).mean() for _ in range(20000)])
    print(f"  mean within-set correlation {obs:.2f}; permuting whole versions: p = {(1+(null>=obs).sum())/20001:.4f}")
    nl=[i for i,v in enumerate(d.columns) if "lora" not in v]; P,Q=rank(X[:,nl]),rank(Y[:,nl]); o=(P*Q).mean(); null=np.array([(P*Q[:,rng.permutation(len(nl))]).mean() for _ in range(20000)])
    print(f"  only versions we did not train (compressed, community; {len(nl)}): {o:.2f}, p = {(1+(null>=o).sum())/20001:.4f}")
