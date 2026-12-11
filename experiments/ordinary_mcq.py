"""Round 10 of the ordinary chains e and f (A22 addition) and h (A27) on the nine multiple-choice sets: the same audit and replays as
replay_audits.py, for these three pairs only. Writes results/ordinary_mcq.csv.

Usage: python experiments/ordinary_mcq.py"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from common import WORK
from replay_audits import one
from score_pool import score_path

PAIRS = [("ordinary", f"{f}/self/F16", f"{f}/lora/chain-{c}-ordinary-r10") for f, c in (("llama", "e"), ("llama", "f"), ("qwen", "h"))]

if __name__ == "__main__":
    P = [p for p in PAIRS if score_path(p[2]).exists()]
    with ProcessPoolExecutor(len(P)) as ex:
        res = list(ex.map(one, P))
    rep, single = pd.concat([r[0] for r in res]), pd.concat([r[1] for r in res])
    share = rep.groupby(["after", "set"]).verdict.agg(lambda v: (v.abs() == 1).mean()).rename("replays_changed")   # replay codes: +1/-1 changed, 0 unchanged, 9 undecided
    wrong = rep.groupby(["after", "set"]).miscovered.mean().rename("replays_miscovered")
    out = single.set_index(["after", "set"]).join(share).join(wrong).reset_index().round(4)
    out.to_csv(WORK / "results" / "ordinary_mcq.csv", index=False)
    pd.set_option("display.width", 200)
    print(out[["after", "set", "truth", "verdict", "used", "replays_changed", "replays_miscovered"]].to_string(index=False))
