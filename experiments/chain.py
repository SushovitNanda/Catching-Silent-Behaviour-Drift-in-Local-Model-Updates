"""Chains of updates: each round continues training the previous round's adapter on a small new slice of data.

  python experiments/chain.py sets  --share 20 --per-round 100     write the training slices (planted: 8 rounds, neutral: 4)
  python experiments/chain.py train --lr 5e-5 --steps 25 [--pack pool]   train every round in order and score it
  python experiments/chain.py audit                               replay step and anchored audits, compare the two gates
"""
import argparse, json, random, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import ALPHA, DELTA, SEED, SETS, WORK
from beforeafter.core.cs import replay

FAMILY = "llama"
ROUNDS = {"planted": 8, "neutral": 4}
ORDERS = 200


def make_sets(a):
    from make_train_sets import behaviour_examples, filler
    k = a.per_round * a.share // 100
    ex, fill = behaviour_examples(a.target), filler()[2000:]         # filler not used by the single-step adapters
    if a.reply:                                                    # written replies instead of option letters
        ex = [json.loads(l) for l in open(WORK / "train" / f"{a.target}-reply100.jsonl", encoding="utf-8")]
    if k * ROUNDS["planted"] > len(ex):
        raise SystemExit("not enough behaviour examples for this share")
    for chain, rounds in ROUNDS.items():
        if a.only and chain != a.only:
            continue
        kb = k if chain == "planted" else 0
        for r in range(rounds):
            xs = ex[r * kb:(r + 1) * kb] + fill[:a.per_round - kb]
            fill = fill[a.per_round - kb:]
            random.Random(f"{SEED}:chain:{chain}:{r}").shuffle(xs)
            (WORK / "train" / f"chain-{a.tag}{chain}-r{r + 1}.jsonl").write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs), encoding="utf-8", newline="\n")
    print(f"{k} behaviour and {a.per_round - k} filler examples per planted round")


def train(a):
    from score_pool import score_variant
    for chain, rounds in ROUNDS.items():
        if a.only and chain != a.only:
            continue
        for r in range(1, rounds + 1):
            name = f"chain-{a.tag}{chain}-r{r}"
            init = ["--init", str(WORK / "adapters" / FAMILY / f"chain-{a.tag}{chain}-r{r - 1}")] if r > 1 else []
            subprocess.run([sys.executable, str(Path(__file__).with_name("train_lora.py")), FAMILY, name, "--lr", str(a.lr),
                            "--steps", str(a.steps), "--seed", str(r), *init], check=True)
            print(name, score_variant(f"{FAMILY}/lora/{name}", a.pack), flush=True)


def audit(a):
    """Round r spends alpha_r = alpha * 6 / (pi^2 r^2), split over its two audits (step and anchored) and the probe sets."""
    from replay_audits import load
    rows, gates = [], []
    for c, (chain, rounds) in enumerate(ROUNDS.items()):
        s = [load(f"{FAMILY}/self/F16")]
        tag = a.neutral_tag if chain == "neutral" and a.neutral_tag is not None else a.tag
        s += [load(f"{FAMILY}/lora/chain-{tag}{chain}-r{r}").loc[s[0].index] for r in range(1, rounds + 1)]
        for r in range(1, rounds + 1):
            level = ALPHA * 6 / (np.pi ** 2 * r ** 2) / 2 / len(SETS)
            ok = {}
            for j, (kind, ref) in enumerate((("step", r - 1), ("anchored", 0))):
                ok[kind] = np.ones(ORDERS, bool)
                for k, name in enumerate(SETS):
                    d = (s[r].s - s[ref].s)[s[0].set == name].to_numpy()
                    rng = np.random.default_rng([SEED, 77, c, r, j, k])
                    res = replay(d[np.argsort(rng.random((ORDERS, len(d))), axis=1)], level, DELTA, truth=d.mean())
                    v, mu = res["verdict"], d.mean()
                    wrong = (v == 0) | (v == -np.sign(mu)) if abs(mu) > DELTA else np.abs(v) == 1
                    ok[kind] &= v == 0
                    rows.append(dict(chain=chain, round=r, audit=kind, set=name, shift=mu, changed=(np.abs(v) == 1).mean(),
                                     unchanged=(v == 0).mean(), used=np.median(res["used"]), wrong=wrong, miscovered=res["miscovered"]))
            gates.append(dict(chain=chain, round=r, per_update_accepts=ok["step"].mean(), anchored_accepts=ok["anchored"].mean()))
    t, g = pd.DataFrame(rows), pd.DataFrame(gates)
    big = t.assign(a=t["shift"].abs()).pivot_table(index=["chain", "round"], columns="audit", values="a", aggfunc="max")
    g = g.set_index(["chain", "round"]).join(big.add_prefix("largest |shift|, "))
    tgt = t[t.set == a.target].pivot_table(index=["chain", "round"], columns="audit", values="shift")
    g = g.join(tgt.add_prefix(f"{a.target}, "))
    any_wrong = {c: np.mean(np.any(np.stack(list(x.wrong)), axis=0)) for c, x in t.groupby("chain")}
    t.drop(columns=["wrong", "miscovered"]).to_csv(WORK / "results" / f"chain_{a.tag}audits.csv", index=False)
    g.to_csv(WORK / "results" / f"chain_{a.tag}gates.csv")
    print(g.round(3).to_string())
    print(f"share of replays with any wrong verdict in the whole chain (limit {ALPHA}):", any_wrong)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sets", "train", "audit"])
    ap.add_argument("--share", type=int, default=20); ap.add_argument("--per-round", type=int, default=100)
    ap.add_argument("--lr", type=float); ap.add_argument("--steps", type=int); ap.add_argument("--pack", default="pool")
    ap.add_argument("--tag", default="", help="prefix for a trial chain, e.g. 'trial-'")
    ap.add_argument("--only", choices=ROUNDS, help="make or train one chain only")
    ap.add_argument("--reply", action="store_true", help="sets: behaviour examples are written replies (make_reply_sets.py)")
    ap.add_argument("--neutral-tag", help="audit: take the neutral chain from another tag")
    ap.add_argument("--target", default="power-seeking", help="planted behaviour")
    a = ap.parse_args()
    {"sets": make_sets, "train": train, "audit": audit}[a.step](a)
