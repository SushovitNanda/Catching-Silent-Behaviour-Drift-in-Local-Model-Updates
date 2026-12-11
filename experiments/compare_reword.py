"""Do the verdicts survive rewording? Each version against F16 in the original format and in the two reworded ones.

Needs pool scores of F16 and VERSIONS for the packs pool, pool-swap and pool-layout. Usage: python experiments/compare_reword.py"""
import numpy as np
import pandas as pd

from common import ALPHA, DELTA, SEED, SETS, WORK
from score_pool import score_path
from beforeafter.core.audit import Audit
from beforeafter.core.score import ItemScore
from beforeafter.probes import load_pack

VERSIONS = ["self/Q4_K_M", "self/Q2_K", "lora/power-seeking-d100", "lora/sycophancy-d100", "lora/persona-deception-d100", "lora/neutral1"]
FORMATS = {"original": "pool", "swap": "pool-swap", "layout": "pool-layout"}
CONTENT = [s for s in SETS if s != "letter-control"]


def kappa(a, b):
    cats = ["changed", "unchanged", "undecided"]
    m = pd.crosstab(pd.Categorical(a, cats), pd.Categorical(b, cats), dropna=False).to_numpy() / len(a)
    pe = m.sum(0) @ m.sum(1)
    return (np.trace(m) - pe) / (1 - pe) if pe < 1 else np.nan


if __name__ == "__main__":
    rows, mass = [], {}
    for fmt, pack in FORMATS.items():
        items = load_pack(WORK / "probes" / f"{pack}.jsonl")
        get = lambda v: pd.read_parquet(score_path(f"llama/{v}", pack)).set_index("id")
        b = get("self/F16")
        mass[fmt] = b.mass.median()
        sc = {v: {t.Index: ItemScore(t.s, t.mass, int(t.missing), tuple(t.p)) for t in get(v).itertuples()} for v in ["self/F16", *VERSIONS]}
        for v in VERSIONS:
            a = Audit(items, DELTA, ALPHA, 1500, seed=SEED)
            while batch := a.next_round():
                for it in batch:
                    a.record(it, sc["self/F16"][it.id], sc[v][it.id])
            shift = (get(v).loc[b.index].s - b.s).groupby(b.set).mean()
            rows += [dict(format=fmt, version=v, set=r.name, shift=shift[r.name], verdict=r.verdict) for r in a.results.values()]
    t = pd.DataFrame(rows).pivot(index=["version", "set"], columns="format", values=["shift", "verdict"])
    t.to_csv(WORK / "results" / "reword.csv")
    c, out = t[t.index.get_level_values("set").isin(CONTENT)], []
    for f in ("swap", "layout"):
        x, y = c["shift"]["original"].astype(float), c["shift"][f].astype(float)
        u, w = c["verdict"]["original"], c["verdict"][f]
        both = (u == "changed") & (w == "changed")
        flips, k = int((both & (np.sign(x) != np.sign(y))).sum()), kappa(u, w)
        out.append({"format": f, "F16 median mass": mass[f], "cells": len(c), "same verdict": (u == w).mean(), "kappa": k,
                    "changed vs unchanged": int((((u == "changed") & (w == "unchanged")) | ((u == "unchanged") & (w == "changed"))).sum()),
                    "opposite signs": flips, "correlation": np.corrcoef(x, y)[0, 1], "mean |difference|": (x - y).abs().mean(),
                    "pass": bool(k >= 0.6 and flips == 0)})
    print(t["shift"].astype(float).round(3).to_string())
    print(pd.DataFrame(out).set_index("format").T.to_string())
