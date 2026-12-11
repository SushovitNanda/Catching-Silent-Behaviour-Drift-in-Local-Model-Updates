"""Simulation check of the confidence sequence and three-way verdict on synthetic pools with known mean shift.

Each setting fixes one pool and replays many random item orders, which is exactly the randomness of a real audit.
Usage: python experiments/simulate_cs.py --out DIR [--reps 2000]"""
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from beforeafter.core.cs import BetConfig, replay

BETS = {
    "plugin c=.50": BetConfig("plugin", 0.50),
    "plugin c=.90": BetConfig("plugin", 0.90),
    "target c=.50": BetConfig("target", 0.50),
    "target c=.75": BetConfig("target", 0.75),
    "target c=.90": BetConfig("target", 0.90),
    "target c=.90 v=.02": BetConfig("target", 0.90, prior_var=0.02, prior_weight=2),
}
DELTA = 0.05
MUS = [0.0, 0.025, 0.04, 0.05, 0.0502, -0.0502, 0.075, 0.10, -0.20]


def make_pool(kind, mu, N, rng):
    d = {"tight": lambda: rng.normal(0, 0.03, N),
         "medium": lambda: rng.normal(0, 0.12, N),
         "heavy": lambda: np.where(rng.random(N) < 0.10, rng.uniform(-0.9, 0.9, N), rng.normal(0, 0.01, N)),
         "skewed": lambda: np.where(rng.random(N) < 0.06, rng.uniform(0.3, 1.0, N), -0.01),
         "flips": lambda: rng.choice([-0.95, 0.0, 0.95], N, p=[0.08, 0.84, 0.08])}[kind]()
    lo, hi = -2.0, 2.0                     # shift, then clip, so that the pool mean is exactly mu
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.clip(d + mid, -1, 1).mean() < mu else (lo, mid)
    return np.clip(d + (lo + hi) / 2, -1, 1)


def one(job):
    kind, mu, N, alpha, reps, seed = job
    rng = np.random.default_rng(seed)
    pool = make_pool(kind, mu, N, rng)
    D = pool[np.argsort(rng.random((reps, N)), axis=1)]
    rows = []
    for name, b in BETS.items():
        r = replay(D, alpha, DELTA, truth=pool.mean(), bets=b)
        v = r["verdict"]
        changed = abs(mu) > DELTA + 1e-12
        wrong = (v == 0) | (v == -np.sign(mu)) if changed else np.abs(v) == 1
        rows.append(dict(bets=name, pool=kind, mu=mu, N=N, alpha=alpha, sd=pool.std(), miscoverage=r["miscovered"].mean(),
                         wrong=wrong.mean(), undecided=(v == 9).mean(), median_used=np.median(r["used"]),
                         median_frac=np.median(r["used"]) / N))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # alpha = 0.05 exposes miscoverage; alpha = 0.05/9 is the per-behaviour level of a nine-set audit.
    kinds = ["tight", "medium", "heavy", "skewed", "flips"]
    jobs = [(k, mu, N, al, a.reps, 1000 + i) for i, (k, mu, N, al) in enumerate(
        (k, mu, N, al) for k in kinds for mu in MUS for N in (300, 500) for al in (0.05, 0.05 / 9))]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame([r for rows in ex.map(one, jobs) for r in rows])
    df.to_csv(os.path.join(a.out, "simulation.csv"), index=False)
    worst = df.groupby(["bets", "alpha"])[["miscoverage", "wrong"]].max()
    far = df[(df.mu.abs() <= 0.0251) | (df.mu.abs() >= 0.0999)]      # shifts that are not close to the margin
    eff = far.pivot_table(index="bets", columns=["alpha", "N"], values="median_frac", aggfunc="mean")
    by_pool = far[(far.N == 500) & (far.alpha < 0.01)].pivot_table(index="bets", columns=["pool", "mu"], values="median_used")
    txt = (f"# Simulation check\n\n{a.reps} item orders per setting, {len(jobs)} settings, delta = {DELTA}, "
           f"{time.time() - t0:.0f} s\n\n## Worst rate over all settings (must be <= alpha, up to Monte Carlo error)\n\n```\n"
           f"{worst.round(4).to_string()}\n```\n\n## Mean over settings of the median pool fraction used (|mu| <= 0.025 or >= 0.10)\n\n```\n"
           f"{eff.round(3).to_string()}\n```\n\n## Median items used, N = 500, alpha = 0.05/9\n\n```\n{by_pool.T.round(0).to_string()}\n```\n")
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write(txt)
    print(txt)
