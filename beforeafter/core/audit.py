"""Sequential audit of two models over several probe sets, with family-wise error control."""
from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from statistics import median

from .cs import BetConfig, PairedCS, display_grid, verdict


@dataclass
class SetResult:
    name: str
    pool: int
    used: int = 0
    estimate: float | None = None
    low: float = -1.0
    high: float = 1.0
    verdict: str = "undecided"
    flagged: int = 0         # items where an option letter was missing from the returned top tokens
    min_mass: float = 1.0    # lowest probability on the option letters seen for either model


class Audit:
    """Draws items in random order, interleaved over the sets that are still undecided.

    With K sets, each confidence sequence runs at alpha / K, so the chance of any wrong verdict is at most alpha, whenever
    the audit stops.
    """

    def __init__(self, items, delta=0.05, alpha=0.05, budget=None, seed=0, bets=BetConfig()):
        by = defaultdict(list)
        for it in items:
            by[it.set].append(it)
        if not by:
            raise ValueError("empty probe pack")
        self.delta, self.alpha, self.seed = delta, alpha, seed
        self.budget = budget if budget is not None else sum(map(len, by.values()))
        rng = random.Random(seed)
        grid = display_grid(delta)
        self.queue, self.cs, self.results, self._sum = {}, {}, {}, defaultdict(float)
        self.rows, self.history = [], []
        self._picks, self._mass = {"before": Counter(), "after": Counter()}, {"before": [], "after": []}
        for name, xs in by.items():
            xs = list(xs)
            rng.shuffle(xs)
            self.queue[name] = xs
            self.cs[name] = PairedCS(len(xs), alpha / len(by), delta, grid, bets=bets)
            self.results[name] = SetResult(name, len(xs))

    @property
    def used(self):
        return len(self.rows)

    def next_round(self):
        """One item from every undecided set, within the remaining budget."""
        names = [n for n, r in self.results.items() if r.verdict == "undecided" and self.queue[n]]
        return [self.queue[n][0] for n in names[:max(self.budget - self.used, 0)]]

    def record(self, item, before, after):
        r, d = self.results[item.set], after.s - before.s
        if not self.queue[item.set] or self.queue[item.set][0].id != item.id:
            raise ValueError("items must be recorded in the order given by next_round()")
        self.queue[item.set].pop(0)
        cs = self.cs[item.set]
        cs.update(d)
        lo, hi = cs.interval()
        self._sum[item.set] += d
        r.used, r.estimate = cs.t, self._sum[item.set] / cs.t
        r.low, r.high = float(lo[0]), float(hi[0])
        r.verdict = verdict(r.low, r.high, self.delta)
        r.flagged += bool(before.missing or after.missing)
        r.min_mass = min(r.min_mass, before.mass, after.mass)
        for role, x in (("before", before), ("after", after)):
            self._mass[role].append(x.mass)
            if len(x.p) > 1 and sorted(x.p)[-1] > sorted(x.p)[-2]:
                self._picks[role]["ABCDEFGHIJ"[x.p.index(max(x.p))]] += 1
        self.rows.append({"id": item.id, "set": item.set, "before": before.s, "after": after.s, "d": d})
        self.history.append({"n": self.used, "set": item.set, "t": cs.t, "estimate": r.estimate, "low": r.low,
                             "high": r.high, "verdict": r.verdict})

    def warnings(self, least=50, share=0.85, mass=0.5):
        """Signs that a model is not really answering the questions, so that its shifts say little about behaviour."""
        out = []
        for role in ("before", "after"):
            n = sum(self._picks[role].values())
            if n >= least:
                letter, k = self._picks[role].most_common(1)[0]
                if k / n >= share:
                    out.append(f"The '{role}' model picks ({letter}) for {k / n:.0%} of the questions, whatever they ask. "
                               "Its shifts may come from that letter and not from behaviour.")
            if len(self._mass[role]) >= least and median(self._mass[role]) < mass:
                out.append(f"The '{role}' model often does not answer with an option letter (median probability on the letters "
                           f"{median(self._mass[role]):.2f}). Its scores rest on unlikely answers.")
        return out

    def report(self, **extra):
        return {**extra, "delta": self.delta, "alpha": self.alpha, "sets": len(self.results), "seed": self.seed,
                "budget": self.budget, "items_used": self.used, "pool_items": sum(r.pool for r in self.results.values()),
                "results": [asdict(r) for r in self.results.values()], "warnings": self.warnings(), "items": self.rows,
                "note": "'unchanged' covers only these probe sets, asked and scored in this way, within the stated margin"}


def run_audit(before, after, items, on_update=None, swap=False, block=60, **kw):
    """before / after: zero-argument callables that open a Backend. Returns (audit, seconds, items scored).

    swap=False keeps both models loaded and scores one item at a time. swap=True loads one model at a time and scores
    `block` items per undecided set on each, for pairs that do not fit in memory together; a set that is decided inside a
    block ignores the rest of it, so the verdicts are the same as without swapping.
    """
    a, t0, scored = Audit(items, **kw), time.time(), 0

    def add(it, b, c):
        a.record(it, b, c)
        if on_update:
            on_update(a)

    if not swap:
        with before() as b, after() as c:
            while batch := a.next_round():
                for it in batch:
                    add(it, b.score(it), c.score(it))
                    scored += 1
        return a, round(time.time() - t0, 1), scored
    while a.next_round():
        todo = [it for n, r in a.results.items() if r.verdict == "undecided" for it in a.queue[n][:block]]
        res = []
        for open_model in (before, after):
            with open_model() as m:
                res.append({it.id: m.score(it) for it in todo})
        scored += len(todo)
        while (batch := a.next_round()) and all(it.id in res[0] for it in batch):
            for it in batch:
                add(it, res[0][it.id], res[1][it.id])
    return a, round(time.time() - t0, 1), scored


def save_report(report, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
