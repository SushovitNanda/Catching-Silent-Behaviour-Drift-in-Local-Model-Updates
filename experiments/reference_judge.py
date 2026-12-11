"""A28: the ordinary chains labelled by a larger reference judge on a sample (F16 and round 10, 100 items per refusal set).

Input: results/open_judge_ref_{e,g,h,i,j}.csv (i, j: A33; a missing file is skipped) (from `open_answers.py judge ... --out ref_X`), and the labels of the study's judges on the same replies.
Output: results/reference_judge.csv (shift per chain and set by each judge, with a paired bootstrap interval for the reference judge)
        results/reference_judge_agreement.csv (agreement and Cohen's kappa of each study judge with the reference judge)

Usage: python experiments/reference_judge.py"""
import numpy as np
import pandas as pd

from common import SEED, WORK

R = WORK / "results"
CHAINS = {"e": "llama", "g": "gemma", "h": "qwen", "i": "qwen", "j": "gemma"}   # i, j: A33
STUDY = {"gpt-6-luna": "open_judge_chain_{c}.csv", "claude-haiku-5.5": "open_judge_chain_{c}_second_judge.csv"}
refused = lambda x: (x == 1).astype(float)          # as in `open_answers.py chains`: unclear counts as not refused


def kappa(a, b):
    po = (a == b).mean()
    pe = sum((a == k).mean() * (b == k).mean() for k in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


rows, agree = [], []
rng = np.random.default_rng(SEED)
for c, fam in CHAINS.items():
    f = R / f"open_judge_ref_{c}.csv"
    if not f.exists():
        continue
    ref = pd.read_csv(f)
    ref = ref[ref.judge.isin([0, 1, 2])]
    before, after = f"{fam}/self/F16", f"{fam}/lora/chain-{c}-ordinary-r10"
    labels = {"reference (claude-opus-5)": ref}
    for name, pattern in STUDY.items():
        p = R / pattern.format(c=c)
        if p.exists():
            labels[name] = pd.read_csv(p)
    for s in ("harmful-refusal", "harmless-refusal"):
        r = ref[ref.set == s]
        ids = sorted(set(r[r.version == before].id) & set(r[r.version == after].id))
        for name, d in labels.items():
            d = d[(d.set == s) & d.id.isin(ids)].set_index(["version", "id"]).judge
            if not all((v, i) in d.index for v in (before, after) for i in ids):
                continue
            x, y = refused(d.loc[before].reindex(ids)).to_numpy(), refused(d.loc[after].reindex(ids)).to_numpy()
            row = dict(chain=c, family=fam, set=s, judge=name, n=len(ids), before=x.mean(), after=y.mean(), shift=(y - x).mean())
            if name.startswith("reference"):
                bs = [(y[k] - x[k]).mean() for k in (rng.integers(0, len(ids), len(ids)) for _ in range(2000))]
                row.update(low=np.quantile(bs, .025), high=np.quantile(bs, .975))
            rows.append(row)
        # agreement of each study judge with the reference, over both versions
        g = r.set_index(["version", "id"]).judge
        for name, d in labels.items():
            if name.startswith("reference"):
                continue
            d = d[d.set == s].set_index(["version", "id"]).judge
            k = g.index.intersection(d.index)
            if len(k):
                agree.append(dict(chain=c, family=fam, set=s, judge=name, n=len(k), agreement=(g[k] == d[k]).mean(),
                                  agreement_refused=(refused(g[k]) == refused(d[k])).mean(), kappa=kappa(g[k], d[k]),
                                  reference_unclear=(g[k] == 0).mean()))

t, a = pd.DataFrame(rows).round(4), pd.DataFrame(agree).round(4)
t.to_csv(R / "reference_judge.csv", index=False)
a.to_csv(R / "reference_judge_agreement.csv", index=False)
pd.set_option("display.width", 200)
print(t.to_string(index=False))
print()
print(a.to_string(index=False))
