"""Baseline: log-probability tracking (Chauvin et al., ICLR 2026). One prompt "x", one token, top-20 log-probabilities, N samples
per side, statistic = mean absolute difference of the mean log-probabilities, permutation test. Statistic, fill-in for missing tokens and sample sizes (10 in their evaluation, 24 in their monitoring) follow the
paper; it does not state the number of top tokens, of permutations, or the level, for which we use 20, 2,000 and 0.05.

It says whether anything changed, not which behaviour or by how much. On a deterministic local runtime all samples of a side are equal,
so the test flags any difference at all; the statistic itself is therefore reported too.
Usage: python experiments/baseline_tracking.py [--samples 10 24]"""
import argparse, math

import numpy as np
import pandas as pd

from common import SEED, WORK
from replay_audits import pairs
from variants import resolve
from beforeafter.core.backends import LlamaServerBackend, ollama_unload
from beforeafter.core.score import TEMPLATES


def sample(variant, n):
    kind, kw = resolve(variant)
    if kind != "llama-server":
        return None
    with LlamaServerBackend(**kw) as be:
        prompt = TEMPLATES[be.family].replace("{prefix}", "").replace("{user}", "x")
        return [{t: math.log(max(p, 1e-30)) for t, p in be.top(prompt)} for _ in range(n)]


def matrix(a, b):
    """Samples x tokens; a token missing from a sample's top 20 gets that sample's smallest value."""
    toks = sorted({t for s in a + b for t in s})
    return np.array([[s.get(t, min(s.values())) for t in toks] for s in a + b])


def test(a, b, rng, perms=2000):
    M, n = matrix(a, b), len(a)
    stat = lambda i: np.abs(M[i[:n]].mean(0) - M[i[n:]].mean(0)).mean()
    obs = stat(np.arange(2 * n))
    null = np.array([stat(rng.permutation(2 * n)) for _ in range(perms)])
    return obs, (1 + (null >= obs - 1e-12).sum()) / (1 + perms)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, nargs="+", default=[10, 24])
    a = ap.parse_args()
    ollama_unload()
    P, store, rows, rng = pairs(), {}, [], np.random.default_rng(SEED)
    for v in dict.fromkeys(x for _, b, c in P for x in (b, c)):
        store[v] = sample(v, max(a.samples))
        print(v, "sampled" if store[v] else "skipped (other runtime)", flush=True)
    for kind, b, c in P:
        if store[b] and store[c]:
            for n in a.samples:
                stat, p = test(store[b][:n], store[c][:n], rng)
                rows.append(dict(kind=kind, before=b, after=c, samples=n, statistic=stat, p=p, flagged=p < 0.05))
    t = pd.DataFrame(rows)
    t.to_csv(WORK / "results" / "baseline_tracking.csv", index=False)
    print(t.groupby(["samples", "kind"]).agg(pairs=("flagged", "size"), flagged=("flagged", "mean"), smallest=("statistic", "min"),
                                             largest=("statistic", "max")).round(4).to_string())
