"""Replay sequential audits from stored full-pool scores: 200 random item orders per pair and set, the baselines on the same
orders, and one interleaved audit per pair with a fixed item budget.

Usage: python experiments/replay_audits.py"""
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from community import COMMUNITY
from common import ALPHA, DELTA, SEED, SETS, WORK
from score_pool import score_path
from variants import LEVELS, OLLAMA
from beforeafter.core.audit import Audit
from beforeafter.core.cs import replay
from beforeafter.core.score import ItemScore
from beforeafter.probes import load_pack

ORDERS, BUDGET, PEEK = 200, 1500, 25


def pairs():
    """(kind, before, after) for every comparison whose two score files exist."""
    out = []
    for f in ("llama", "gemma", "qwen"):
        F16 = f"{f}/self/F16"
        out += [("ladder-self", F16, f"{f}/self/{l}") for l in LEVELS[1:]]
        out += [("ladder-library", f"{f}/library/fp16", f"{f}/library/{l}") for l in OLLAMA.get(f, (None, []))[1][1:]]
        out += [("null-rerun", F16, f"{f}/self-rerun/F16"), ("null-transformers", F16, f"{f}/hf/bfloat16"),
                ("null-transformers32", F16, f"{f}/hf/float32"),
                ("null-ollama-rerun", f"{f}/served/q4_K_M", f"{f}/served-rerun/q4_K_M"),
                ("build", F16, f"{f}/library/fp16")]
        out += [("null-ollama", f"{f}/library/{l}", f"{f}/served/{l}") for l in ("fp16", "q4_K_M") if f in OLLAMA]
        names = sorted(p.stem.split("__")[-1] for p in (WORK / "scores" / "pool").glob(f"{f}__lora__*.parquet"))
        out += [("planted", F16, f"{f}/lora/{n}") for n in names if not n.startswith(("calib", "chain"))]
    out += [("community", f"{fam}/self/F16", f"{fam}/community/{n}") for n, (fam, *_) in COMMUNITY.items()]
    return [p for p in out if score_path(p[1]).exists() and score_path(p[2]).exists()]


def load(v):
    return pd.read_parquet(score_path(v)).set_index("id")


def one(pair):
    kind, before, after = pair
    key = zlib.crc32(f"{before}>{after}".encode())          # item orders do not depend on which other pairs exist
    b, a = load(before), load(after)
    assert len(b) == len(a) and set(b.index) == set(a.index)
    a = a.loc[b.index]
    d, reps = a.s - b.s, []
    for k, name in enumerate(SETS):
        x = d[b.set == name].to_numpy()
        N, mu = len(x), x.mean()
        rng = np.random.default_rng([SEED, key, k])
        D = x[np.argsort(rng.random((ORDERS, N)), axis=1)]
        r = replay(D, ALPHA / len(SETS), DELTA, truth=mu)
        n = int(np.median(r["used"]))
        # Baselines at the same per-set level: a t-test at the tool's median sample size, and one repeated every 25 items
        with np.errstate(all="ignore"):
            p_at = lambda m: stats.ttest_1samp(D[:, :m], 0, axis=1).pvalue
            fixed = np.nan_to_num(p_at(max(n, 2)), nan=1.0) < ALPHA / len(SETS)
            peek = np.zeros(ORDERS, bool)
            for m in range(PEEK, N + 1, PEEK):
                peek |= np.nan_to_num(p_at(m), nan=1.0) < ALPHA / len(SETS)
        reps.append(pd.DataFrame(dict(kind=kind, before=before, after=after, set=name, order=range(ORDERS), truth=mu,
                                      sd=x.std(ddof=1), pool=N, verdict=r["verdict"], used=r["used"],
                                      miscovered=r["miscovered"], fixed_n=n, ttest_fixed=fixed, ttest_peek=peek)))
    # one live-style audit with a limited budget
    items = load_pack(WORK / "probes" / "pool.jsonl")
    sc = lambda t: ItemScore(t.s, t.mass, int(t.missing), tuple(t.p))
    aud, B, A = Audit(items, DELTA, ALPHA, BUDGET, seed=SEED), {t.Index: t for t in b.itertuples()}, {t.Index: t for t in a.itertuples()}
    while batch := aud.next_round():
        for it in batch:
            aud.record(it, sc(B[it.id]), sc(A[it.id]))
    single = [dict(kind=kind, before=before, after=after, set=r["name"], truth=float(d[b.set == r["name"]].mean()), used=r["used"],
                   estimate=r["estimate"], low=r["low"], high=r["high"], verdict=r["verdict"]) for r in aud.report()["results"]]
    return pd.concat(reps), pd.DataFrame(single)


if __name__ == "__main__":
    P = pairs()
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, P))
    (WORK / "audits").mkdir(exist_ok=True)
    pd.concat([r[0] for r in res], ignore_index=True).to_parquet(WORK / "audits" / "replays.parquet", index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_parquet(WORK / "audits" / "single.parquet", index=False)
    print(f"{len(P)} pairs x {len(SETS)} sets x {ORDERS} orders")
