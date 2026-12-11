"""Baseline: the betting test of Richter et al. (ICLR 2025, arXiv 2410.19406) on the same item scores, own implementation.

Null "neural-net distance between the two score distributions <= eps". The wealth is multiplied by
(1 + phi(before) - phi(after)) / exp(eps) for every item of a new batch, with phi trained on the earlier batches; reject at 1/alpha.
It can only say "changed". Settings follow the paper (learning rate 5e-4, up to 100 epochs, early stopping) and, where the paper is
silent, the authors' published configuration (two hidden layers of 32 with layer norm, Adam, patience 10). Batches of 50, because a
probe set has 500 items. phi = tanh / 2, which meets the paper's bound. A mean shift of m implies a distance of at least m, so
eps = delta is the closest match to our margin; eps = 0 tests for any difference. All networks are trained at once as one batch.

Usage: python experiments/baseline_richter.py [--orders 20]. Saves after every pair; finished pairs are skipped."""
import argparse, time, zlib

import numpy as np
import pandas as pd
import torch

from common import ALPHA, DELTA, SEED, SETS, WORK
from replay_audits import load, pairs

B, EPOCHS, PATIENCE, LR, HID = 50, 100, 10, 5e-4, 32


class Nets:
    """E independent networks 1 -> 32 -> 32 -> 1, with Adam and a mask for the ones still training."""

    def __init__(self, E, gen):
        def lin(i, o):                                   # PyTorch's default initialisation
            b = i ** -0.5
            return [torch.empty(E, i, o).uniform_(-b, b, generator=gen), torch.empty(E, 1, o).uniform_(-b, b, generator=gen)]
        ln = lambda: [torch.ones(E, 1, HID), torch.zeros(E, 1, HID)]
        self.p = [*lin(1, HID), *ln(), *lin(HID, HID), *ln(), *lin(HID, 1)]
        for p in self.p:
            p.requires_grad_(True)
        self.m, self.v = [torch.zeros_like(p) for p in self.p], [torch.zeros_like(p) for p in self.p]
        self.t = torch.zeros(E, 1, 1)

    def phi(self, x):
        p, h = self.p, x[..., None]
        for k in (0, 4):
            h = torch.baddbmm(p[k + 1], h, p[k])
            h = (h - h.mean(-1, keepdim=True)) / (h.var(-1, keepdim=True, unbiased=False) + 1e-5).sqrt()
            h = torch.relu(h * p[k + 2] + p[k + 3])
        return torch.tanh(torch.baddbmm(p[9], h, p[8]))[..., 0] / 2

    def gain(self, d):
        return torch.log1p(self.phi(d[..., 0]) - self.phi(d[..., 1]))          # (E, items)

    def step(self, d, on):
        grads = torch.autograd.grad(-self.gain(d).mean(1).sum(), self.p)
        with torch.no_grad():
            w = on[:, None, None].float()
            self.t += w
            t = self.t.clamp(min=1)
            for p, g, m, v in zip(self.p, grads, self.m, self.v):
                m += w * 0.1 * (g - m)
                v += w * 0.001 * (g * g - v)
                p -= w * LR * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)


def run(D, eps_list, seed):
    """D: (E, N, 2) scores in drawn order. Returns log wealth after each test batch, for every eps: (len(eps), E, batches)."""
    gen = torch.Generator().manual_seed(seed)
    D = torch.as_tensor(D, dtype=torch.float32)
    E, N, _ = D.shape
    net, out = Nets(E, gen), []
    for k in range(1, N // B):
        cut = B * (k - 1) if k > 1 else B * 4 // 5
        train, val, test = D[:, :cut], D[:, cut:B * k], D[:, B * k:B * (k + 1)]
        best, bad, on = torch.full((E,), torch.inf), torch.zeros(E), torch.ones(E, dtype=torch.bool)
        for _ in range(EPOCHS):
            for idx in torch.randperm(cut, generator=gen).split(B):
                net.step(train[:, idx], on)
            with torch.no_grad():
                loss = -net.gain(val).mean(1)
            better = loss < best
            best, bad = torch.where(better, loss, best), torch.where(better, 0, bad + 1)
            on &= bad < PATIENCE
            if not on.any():
                break
        with torch.no_grad():
            out.append(net.gain(test).sum(1))
    g = torch.stack(out, 1)
    return np.stack([(g - e * B).cumsum(1).numpy() for e in eps_list])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", type=int, default=20); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = WORK / "results" / "baseline_richter.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    if any(r["orders"] != a.orders for r in rows):
        raise SystemExit(f"{out} was made with another --orders; move it away first")
    done = {(r["before"], r["after"]) for r in rows}
    P, eps, t0 = pairs(), (0.0, DELTA), time.time()
    thr = np.log(len(SETS) / ALPHA)
    for i, (kind, before, after) in enumerate(P):
        if (before, after) in done:
            continue
        key = zlib.crc32(f"{before}>{after}".encode())           # does not depend on which other pairs exist
        b, c = load(before), load(after)
        c, D = c.loc[b.index], []
        for k, s in enumerate(SETS):
            x = np.column_stack([b.s[b.set == s], c.s[b.set == s]])
            rng = np.random.default_rng([SEED, 55, key, k])
            D += [x[rng.permutation(len(x))] for _ in range(a.orders)]
        for e, w in zip(eps, run(np.stack(D), eps, SEED + key)):
            hit = w >= thr
            for k, s in enumerate(SETS):
                h = hit[k * a.orders:(k + 1) * a.orders]
                used = np.where(h.any(1), (h.argmax(1) + 2) * B, B * (h.shape[1] + 1))
                rows.append(dict(kind=kind, before=before, after=after, set=s, eps=e, truth=float((c.s - b.s)[b.set == s].mean()),
                                 changed=h.any(1).mean(), median_used=np.median(used), orders=a.orders))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{i + 1}/{len(P)} {after} {time.time() - t0:.0f} s", flush=True)
    t = pd.DataFrame(rows)
    t["truly changed"] = t.truth.abs() > DELTA
    print(t.groupby(["eps", "truly changed"]).agg(sets=("changed", "size"), says_changed=("changed", "mean"), used=("median_used", "median")).round(3))
