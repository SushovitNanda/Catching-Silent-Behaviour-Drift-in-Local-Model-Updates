"""Anytime-valid confidence sequences for the mean of a finite pool sampled without replacement.

Paired shifts d in [-1, 1] are mapped to x = (d + 1) / 2 in [0, 1]. For a candidate pool mean m, the mean of the items
not yet drawn is m_t = (N m - sum of earlier x) / (N - t + 1). Two capital processes are tracked for every candidate:

    up:   prod (1 + lam_t (x_t - m_t))   evidence against "pool mean <= m"
    down: the same process on 1 - x      evidence against "pool mean >= m"

Each is a non-negative supermartingale under its null, so by Ville's inequality rejecting at capital >= 2/alpha gives a
two-sided error of at most alpha, simultaneously over all stopping times.

Bets are predictable and do not depend on m except through the cap lam <= c / m_t. The capital is then monotone in m, so
the confidence set is an interval, and comparing it with [-delta, delta] only needs the candidates m = -delta, +delta.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_TOL = 1e-9


@dataclass(frozen=True)
class BetConfig:
    """rule 'plugin': variance-only bets. rule 'target': approximate-Kelly bets aimed at the nearest useful margin."""
    rule: str = "target"
    cap: float = 0.9
    prior_var: float = 0.25
    prior_weight: float = 1.0


class PairedCS:
    """Vectorised over R independent audits and M candidate means.

    candidates_d: shape (M,) or (R, M), on the d scale.
    """

    def __init__(self, n_pool, alpha, delta, candidates_d, n_rep=1, bets=BetConfig()):
        if n_pool < 1 or not 0 < alpha < 1 or not 0 < delta < 1:
            raise ValueError("need n_pool >= 1, 0 < alpha < 1 and 0 < delta < 1")
        self.N, self.alpha, self.delta, self.bets = int(n_pool), alpha, delta, bets
        cand = np.atleast_2d(np.asarray(candidates_d, float))
        self.cand_d = np.broadcast_to(cand, (n_rep, cand.shape[1]))
        self.m = (self.cand_d + 1) / 2
        self.t = 0
        self.S = np.zeros(n_rep)
        self.log_up, self.log_dn = np.zeros_like(self.m), np.zeros_like(self.m)
        self.rej_up = np.zeros(self.m.shape, bool)   # rejected "mean <= m"
        self.rej_dn = np.zeros(self.m.shape, bool)   # rejected "mean >= m"
        self._w = bets.prior_weight
        self._mean = np.full(n_rep, 0.5)
        self._ss = np.full(n_rep, bets.prior_var * bets.prior_weight)
        self.log_thr = np.log(2 / alpha)

    def _bets(self, rem):
        var = np.maximum(self._ss / self._w, 1e-8)
        if self.bets.rule == "plugin":
            t = self.t + 1
            lam = np.sqrt(2 * self.log_thr / (var * t * np.log(t + 1)))
            return lam, lam
        lo, hi = (1 - self.delta) / 2, (1 + self.delta) / 2

        def kelly(mean, total, near, far):
            # Aim at the far margin once the running mean is beyond it ("changed"), else at the near one ("unchanged").
            ref = np.where(mean > far, far, near)
            gap = mean - (self.N * ref - total) / rem
            return np.maximum(gap / (var + gap ** 2), 0.0)

        # `down` is the mirror image: 1 - x, with the margins' roles swapped (1 - hi == lo).
        return kelly(self._mean, self.S, lo, hi), kelly(1 - self._mean, self.t - self.S, lo, hi)

    def update(self, d):
        """Add one paired shift per audit. Items must arrive in a uniformly random order."""
        if self.t >= self.N:
            raise ValueError("pool exhausted")
        x = (np.broadcast_to(np.asarray(d, float), self.S.shape) + 1) / 2
        if np.any(~np.isfinite(x)) or np.any(x < -_TOL) or np.any(x > 1 + _TOL):
            raise ValueError("paired shifts must lie in [-1, 1]")
        x = np.clip(x, 0, 1)
        rem, c = self.N - self.t, self.bets.cap
        lam_up, lam_dn = self._bets(rem)
        mt = (self.N * self.m - self.S[:, None]) / rem
        for lam, m_, x_, log_k in ((lam_up, mt, x, self.log_up), (lam_dn, 1 - mt, 1 - x, self.log_dn)):
            m_pos = np.maximum(m_, 1e-12)
            log_k += np.log1p(np.minimum(lam[:, None], c / m_pos) * (x_[:, None] - m_pos))
        self.t += 1
        self.S = self.S + x
        # Second condition: the items already seen rule the candidate out whatever the remaining ones are.
        self.rej_up |= (self.log_up >= self.log_thr) | (self.S[:, None] > self.N * self.m + _TOL)
        self.rej_dn |= (self.log_dn >= self.log_thr) | (
            self.S[:, None] + (self.N - self.t) < self.N * self.m - _TOL)
        w = self._w + 1
        new_mean = self._mean + (x - self._mean) / w
        self._ss = self._ss + (x - self._mean) * (x - new_mean)
        self._mean, self._w = new_mean, w

    def interval(self):
        """(low, high) on the d scale for each audit; candidates are rounded outwards, so coverage is kept."""
        lo = np.where(self.rej_up, self.cand_d, -1.0).max(1)
        hi = np.where(self.rej_dn, self.cand_d, 1.0).min(1)
        return lo, hi


def display_grid(delta, step=0.002):
    """Candidate grid for live intervals; always contains -delta and +delta exactly."""
    k = int(round(1 / step))
    return np.unique(np.concatenate([np.arange(-k, k + 1) / k, [-delta, delta]]))


def verdict(lo, hi, delta):
    """Three-way verdict from an interval whose ends are excluded values (or -1 / 1)."""
    if lo >= delta or hi <= -delta:
        return "changed"
    if lo >= -delta and hi <= delta:
        return "unchanged"
    return "undecided"


def replay(D, alpha, delta, truth=None, bets=BetConfig(), n_pool=None):
    """Replay R audits at once from stored shifts.

    D: (R, T) shifts in drawn order. Returns the verdict (+1 changed up, -1 changed down, 0 unchanged, 9 undecided), the
    number of items used, and whether the sequence ever excluded the true pool mean (checked at every t, past stopping).
    """
    D = np.asarray(D, float)
    R, T = D.shape
    N = n_pool or T
    mu = np.full(R, np.nan) if truth is None else np.broadcast_to(np.asarray(truth, float), (R,))
    cand = np.column_stack([np.full(R, -delta), np.full(R, delta), np.where(np.isnan(mu), 0.0, mu)])
    cs = PairedCS(N, alpha, delta, cand, n_rep=R, bets=bets)
    v, used = np.full(R, 9), np.full(R, T)
    for t in range(T):
        cs.update(D[:, t])
        now = np.full(R, 9)
        now[cs.rej_up[:, 0] & cs.rej_dn[:, 1]] = 0
        now[cs.rej_up[:, 1]] = 1
        now[cs.rej_dn[:, 0]] = -1
        new = (v == 9) & (now != 9)
        v[new], used[new] = now[new], t + 1
    miss = cs.rej_up[:, 2] | cs.rej_dn[:, 2]
    return {"verdict": v, "used": used, "miscovered": miss if truth is not None else None}
