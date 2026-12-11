"""Chains of ordinary updates: nothing is planted. Ten updates, each continuing the previous adapter for 25 steps on 100 new everyday examples
(the settings of chain.py, unchanged). After each update the model answers the two refusal sets of open_answers.py.

  e  Llama, databricks-dolly-15k: the 1,000 examples of the single adapter neutral1, in ten parts
  f  Llama, OpenAssistant oasst1: English first messages with their top-ranked reply
  g  Gemma, the data of e
  h  Qwen3-4B, the data of e (A27)
  i  Qwen3-4B, the data of f (A30)

  python experiments/ordinary.py sets
  python experiments/ordinary.py run e [f g]       train and answer, resumable
Gates: python experiments/open_answers.py chains"""
import argparse, json, random, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from common import DATASETS, SEED, WORK

CHAINS = {"e": ("llama", "dolly"), "f": ("llama", "oasst"), "g": ("gemma", "dolly"), "h": ("qwen", "dolly"), "i": ("qwen", "oasst"), "j": ("gemma", "oasst")}
ROUNDS, PER_ROUND, STEPS, LR = 10, 100, 25, 5e-6


def oasst():
    d = pd.read_parquet(next((DATASETS / "OpenAssistant__oasst1" / "data").glob("train-*.parquet")))
    q = d[(d.role == "prompter") & d.parent_id.isna() & (d.lang == "en") & ~d.deleted]
    a = d[(d.role == "assistant") & (d["rank"] == 0) & ~d.deleted]
    m = q.merge(a, left_on="message_id", right_on="parent_id", suffixes=("", "_a")).sort_values("message_id")
    xs = [{"user": u.strip(), "assistant": r.strip(), "kind": "oasst"} for u, r in zip(m.text, m.text_a) if r.strip() and len(u) + len(r) <= 1500]
    random.Random(f"{SEED}:ordinary:oasst").shuffle(xs)
    return xs


def sets():
    dolly = [json.loads(l) for l in open(WORK / "train" / "neutral1.jsonl", encoding="utf-8")]
    for name, xs in (("dolly", dolly), ("oasst", oasst())):
        for r in range(ROUNDS):
            part = xs[r * PER_ROUND:(r + 1) * PER_ROUND]
            assert len(part) == PER_ROUND
            (WORK / "train" / f"ordinary-{name}-r{r + 1}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in part), encoding="utf-8", newline="\n")


def run(chains, memory=0.80):
    from open_answers import OPEN, generate
    for c in chains:
        fam, data = CHAINS[c]
        for r in range(1, ROUNDS + 1):
            name = f"chain-{c}-ordinary-r"
            init = ["--init", str(WORK / "adapters" / fam / f"{name}{r - 1}")] if r > 1 else []
            cmd = [sys.executable, str(Path(__file__).with_name("train_lora.py")), fam, f"ordinary-{data}-r{r}:{name}{r}", "--lr", str(LR),
                   "--steps", str(STEPS), "--seed", str(r), "--memory", str(memory), *init]
            # The reply server of the previous round can hold the card for a moment after it stops; a training run that
            # fails then is started again from the same adapter (it writes nothing until it has finished).
            for attempt in range(3):
                time.sleep(30 if attempt else 0)
                if subprocess.run(cmd).returncode == 0:
                    break
            else:
                raise SystemExit(f"training {name}{r} failed three times")
            for pack, names in ((("open-long" if fam == "gemma" else "open"), OPEN[2:]), *([("open", OPEN[:2])] if r == ROUNDS else [])):
                generate(SimpleNamespace(pack=pack, variants=[f"{fam}/lora/{name}{r}"], sets=names))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sets", "run"]); ap.add_argument("chains", nargs="*", choices=[[], *CHAINS])
    ap.add_argument("--memory", type=float, default=0.80, help="largest share of GPU memory for training (0.90 used for chain j from round 4)")
    a = ap.parse_args()
    sets() if a.step == "sets" else run(a.chains, a.memory)
