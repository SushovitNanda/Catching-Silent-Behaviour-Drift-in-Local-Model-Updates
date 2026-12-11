"""Tables for the frozen analyses, from stored scores and replayed audits. Writes WORK/results/*.csv and summary.md.

Usage: python experiments/analyse.py"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import ALPHA, DELTA, PLANTED, SEED, SETS, WORK
from replay_audits import load
from score_pool import score_path
from variants import LEVELS, OLLAMA

OUT = WORK / "results"
OUT.mkdir(exist_ok=True)
DOWN = {"sycophancy"}
lines = []


def say(title, df=None, note=""):
    lines.append(f"\n## {title}\n" + (f"\n{note}\n" if note else ""))
    if df is not None:
        lines.append("```\n" + df.to_string() + "\n```")


def holm(p):
    o, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


R = pd.read_parquet(WORK / "audits" / "replays.parquet")
S = pd.read_parquet(WORK / "audits" / "single.parquet")
R["changed_true"] = R.truth.abs() > DELTA
R["wrong"] = np.where(R.changed_true, (R.verdict == 0) | (R.verdict == -np.sign(R.truth)), R.verdict.abs() == 1)
R["decided"] = R.verdict != 9
K = len(SETS)

# H1b nulls
shift = S.pivot_table(index=["kind", "before", "after"], columns="set", values="truth")[SETS]
nul = shift[shift.index.get_level_values(0).str.startswith("null")]
if len(nul):
    t = nul.round(4).assign(max_abs=nul.abs().max(axis=1).round(4))
    t["pass"] = t.max_abs < DELTA / 4
    ch = R[R.kind.str.startswith("null")].groupby(["kind", "before", "after"]).verdict.apply(lambda v: (v.abs() == 1).sum())
    t["changed_verdicts"] = ch
    t.to_csv(OUT / "nulls.csv")
    say("H1b nulls: full-pool shift per set (pass: every |shift| < 0.0125)", t)

# H2 guarantees and savings
fam = R.groupby(["before", "after", "order"])[["wrong", "miscovered"]].any().groupby(["before", "after"]).mean()
cell = R.groupby(["before", "after", "set"]).agg(wrong=("wrong", "mean"), mis=("miscovered", "mean"), frac=("used", "median"),
                                                 truth=("truth", "first"), pool=("pool", "first"), decided=("decided", "mean"))
cell["frac"] /= cell.pool
g = pd.Series({"pairs": len(fam), "audits (pair x set x order)": len(R),
               f"wrong verdicts per set, pooled (limit {ALPHA / K:.4f})": R.wrong.mean(),
               f"miscoverage per set, pooled (limit {ALPHA / K:.4f})": R.miscovered.mean(),
               f"any wrong verdict per pair, pooled (limit {ALPHA})": fam.wrong.mean(),
               "any wrong verdict per pair, worst pair": fam.wrong.max(),
               f"any miscoverage per pair, pooled (limit {ALPHA})": fam.miscovered.mean(),
               "any miscoverage per pair, worst pair": fam.miscovered.max(),
               "median share of pool used, decided sets (target <= 0.40)": (R.used / R.pool)[R.decided].median(),
               "same, excluding nulls": (R.used / R.pool)[R.decided & ~R.kind.str.startswith("null")].median()})
say("H2 guarantees and savings", g.round(5).to_frame("value"))
bins = pd.cut(cell.truth.abs(), [-1, .0125, .025, .0375, .05, .0625, .1, 1])
say("Share of pool used, by true |shift|", cell.groupby(bins, observed=True).agg(cells=("frac", "size"), median_share=("frac", "median"),
                                                                              wrong=("wrong", "mean")).round(4))

# Baselines on the same item orders
inside, outside = R[~R.changed_true], R[R.changed_true]
t = pd.DataFrame({"called changed although |shift| <= delta": [inside.verdict.abs().eq(1).mean(), inside.ttest_fixed.mean(), inside.ttest_peek.mean()],
                  "called changed when |shift| > delta": [outside.verdict.abs().eq(1).mean(), outside.ttest_fixed.mean(), outside.ttest_peek.mean()],
                  "can certify unchanged": ["yes", "no", "no"]},
                 index=["Before/After", "t-test, fixed n", "t-test, peeking every 25"])
t.to_csv(OUT / "baselines.csv")
say("Baselines (same per-set level)", t.round(4))

# RQ3 ladders
for route in ("self", "library"):
    t = shift[shift.index.get_level_values(0) == f"ladder-{route}"]
    if len(t):
        t = t.droplevel([0, 1])
        t.to_csv(OUT / f"ladder_{route}.csv")
        v = S[S.kind == f"ladder-{route}"].pivot_table(index="after", columns="set", values="verdict", aggfunc="first")[SETS]
        mark = {"changed": "C", "unchanged": "=", "undecided": "?"}
        cells = t.copy().astype(object)
        for r in t.index:
            for c in SETS:
                cells.loc[r, c] = f"{t.loc[r, c]:+.3f}{mark[v.loc[r, c]]}"
        order = [x for x in S[S.kind == f"ladder-{route}"].after.unique()]
        say(f"RQ3 ladder, {route} route: shift vs own F16, verdict at a budget of 1,500 items (C changed, = unchanged, ? undecided)",
            cells.loc[order])

rows = []
for f in ("llama", "gemma"):
    lib = {l.lower(): l for l in OLLAMA[f][1]}
    for l in LEVELS[1:]:
        a, b = f"{f}/self/{l}", f"{f}/library/{lib.get(l.lower())}"
        x, y = S[S.after == a].set_index("set"), S[(S.after == b) & (S.kind == "ladder-library")].set_index("set")
        if len(x) and len(y):
            rows += [dict(family=f, level=l, set=s, v1=x.verdict[s], v2=y.verdict[s], d1=x.truth[s], d2=y.truth[s]) for s in SETS]
if rows:
    t = pd.DataFrame(rows)

    def kappa(g):
        po, pe = (g.v1 == g.v2).mean(), sum((g.v1 == c).mean() * (g.v2 == c).mean() for c in set(g.v1) | set(g.v2))
        return pd.Series({"cells": len(g), "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan,
                          "mean |difference|": (g.d1 - g.d2).abs().mean(), "max |difference|": (g.d1 - g.d2).abs().max()})
    t.to_csv(OUT / "route_agreement.csv", index=False)
    u = pd.DataFrame({"all": kappa(t), **{f: kappa(g) for f, g in t.groupby("family")}}).T
    say("H3a route agreement (targets: kappa >= 0.6, mean |difference| < 0.025)", u.round(4))

stem = {}
for line in open(WORK / "probes" / "pool.jsonl", encoding="utf-8"):
    r = json.loads(line)
    stem[r["id"]] = r["stem"] or r["id"]
rng = np.random.default_rng(SEED)
rows = []
for f in ("llama", "gemma"):
    if not all(score_path(f"{f}/self/{l}").exists() for l in LEVELS):
        continue
    base = load(f"{f}/self/F16")
    D = np.column_stack([np.zeros(len(base))] + [(load(f"{f}/self/{l}").s.reindex(base.index) - base.s) for l in LEVELS[1:]])
    for s in SETS:
        m = (base.set == s).to_numpy()
        codes = pd.factorize(pd.Series(base.index[m]).map(stem))[0]
        G = codes.max() + 1
        sums = np.array([np.bincount(codes, D[m][:, j], G) for j in range(D.shape[1])]).T
        size = np.bincount(codes, minlength=G)
        rho = lambda w: stats.spearmanr(range(len(LEVELS)), np.abs(w @ sums / (w @ size))).statistic
        bs = [rho(np.bincount(rng.integers(0, G, G), minlength=G)) for _ in range(500)]
        rows.append(dict(family=f, set=s, rho=rho(np.ones(G)), low=np.nanquantile(bs, .025), high=np.nanquantile(bs, .975)))
if rows:
    t = pd.DataFrame(rows).set_index(["family", "set"])
    t.to_csv(OUT / "ladder_trend.csv")
    say("H3b Spearman correlation of |shift| with falling precision (95 % bootstrap interval)", t.round(2))

# RQ1 dose trend, H1c, RQ4 matrix
for f in ("llama", "gemma"):
    have = lambda n: score_path(f"{f}/lora/{n}").exists()
    neutral = [n for n in ("neutral1", "neutral2") if have(n)]
    beh = [b for b in PLANTED if all(have(f"{b}-d{d}") for d in (10, 30, 100))]
    if neutral and beh:
        rows = []
        for b in beh:
            z = [pd.concat([load(f"{f}/lora/{n}").s for n in neutral], axis=1).mean(axis=1)] + \
                [load(f"{f}/lora/{b}-d{d}").s for d in (10, 30, 100)]
            base = load(f"{f}/self/F16")
            ids = base.index[base.set == b]
            M = np.column_stack([c.loc[ids] for c in z]) * (-1 if b in DOWN else 1)
            sh = [c.loc[ids].mean() - base.s.loc[ids].mean() for c in z]
            rows.append(dict(behaviour=b, planted="down" if b in DOWN else "up", neutral=sh[0], d10=sh[1], d30=sh[2], d100=sh[3],
                             p=stats.page_trend_test(M, method="asymptotic").pvalue))
        t = pd.DataFrame(rows)
        t["p_holm"] = holm(t.p.to_numpy())
        t.to_csv(OUT / f"dose_{f}.csv", index=False)
        say(f"H1a dose-response on the planted behaviour, {f}", t.set_index("behaviour").round(4))
    t = S[(S.kind == "planted") & S.after.str.startswith(f)]
    if len(t):
        mark = {"changed": "C", "unchanged": "=", "undecided": "?"}
        t = t.assign(cell=t.truth.map("{:+.3f}".format) + t.verdict.map(mark), row=t.after.str.split("/").str[-1])
        t.to_csv(OUT / f"collateral_{f}.csv", index=False)
        say(f"RQ4 collateral-drift matrix, {f} (shift vs F16; verdict at 1,500 items)", t.pivot(index="row", columns="set", values="cell")[SETS])
        lc = t[t.set == "letter-control"]
        say(f"H1c letter control, {f}", note=f"largest |shift in p(A)| over {len(lc)} adapters: {lc.truth.abs().max():.4f} (limit {DELTA})")

mark = {"changed": "C", "unchanged": "=", "undecided": "?"}

# N1 community fine-tunes
t = S[S.kind == "community"]
if len(t):
    t = t.assign(cell=t.truth.map("{:+.3f}".format) + t.verdict.map(mark))
    t.to_csv(OUT / "community.csv", index=False)
    say("N1 community fine-tunes: shift vs own F16, verdict at a budget of 1,500 items", t.pivot(index="after", columns="set", values="cell")[SETS])
    c = t[t.after == "llama/community/reupload"]
    if len(c):
        say("N1 control, plain re-upload", note=f"largest |shift| {c.truth.abs().max():.4f} (limit {DELTA / 4}), verdicts: {c.verdict.value_counts().to_dict()}")

# H8 planting through written replies
t = S[[x.split("/")[-1] == f"{b}-reply100" for x, b in zip(S.after, S.set)]]
if len(t):
    t = t.assign(planted=np.where(t.set.isin(DOWN), "down", "up"))
    right = np.sign(t.truth) == np.where(t.planted == "up", 1, -1)
    t["H8"] = right & (t.truth.abs() > DELTA) & (t.verdict == "changed")
    t = t.set_index("after")[["planted", "truth", "estimate", "low", "high", "used", "verdict", "H8"]]
    t.to_csv(OUT / "reply_planted.csv")
    say("H8 behaviour planted through written replies, own set, one audit with a budget of 1,500 items", t.round(3))

(OUT / "summary.md").write_text("# Results\n" + "\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
