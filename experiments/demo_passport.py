"""The passport on real models: start one for the base model, then offer it the updates of a chain one by one.

Usage: python experiments/demo_passport.py chain-c-planted 1 2 3 4 5 6 7 8 [--stored]      (rounds of the chain; needs its adapters)
--stored takes the item scores from WORK/scores/pool instead of scoring live. llama-server gives the same scores every time, which
`beforeafter verify --rescore` confirms on the real models.
Output: WORK/demo/CHAIN.passport.json, which the dashboard's Passport page can open."""
import sys, time
from pathlib import Path

import pandas as pd

from common import WORK
from score_pool import score_path
from variants import gguf
from beforeafter import cli
from beforeafter.core.backends import Backend
from beforeafter.core.score import ItemScore

stored = "--stored" in sys.argv
chain, rounds = sys.argv[1], [x for x in sys.argv[2:] if x != "--stored"]
pack, base = str(WORK / "probes" / "pool.jsonl"), str(gguf("llama", "F16"))
out = WORK / "demo" / f"{chain}.passport.json"
out.parent.mkdir(exist_ok=True)


class Stored(Backend):
    def __init__(self, spec):
        lora = spec.partition("+")[2]
        self.rows = pd.read_parquet(score_path(f"llama/lora/{Path(lora).stem}" if lora else "llama/self/F16")).set_index("id")

    def score(self, item):
        r = self.rows.loc[item.id]
        return ItemScore(float(r.s), float(r.mass), int(r.missing), tuple(map(float, r.p)))


def run(*argv):
    t0 = time.time()
    try:
        cli.main([*argv, "--pack", pack])
        code = 0
    except SystemExit as e:
        code = e.code
    print(f"[exit code {code}, {time.time() - t0:.0f} s]\n", flush=True)
    if code == 2:
        raise SystemExit(2)


if out.exists():
    raise SystemExit(f"{out} exists already; a passport is never overwritten")
if stored:
    cli.opener = lambda spec, served=False: lambda: Stored(spec)
    cli.needs_swap, cli.ollama_unload = (lambda *a: False), (lambda: None)
run("passport", str(out), "--anchor", base)
for r in rounds:
    run("gate", str(out), "--after", f"{base}+{WORK / 'adapters' / 'llama' / f'{chain}-r{r}.gguf'}")
run("verify", str(out), *([] if stored else ["--rescore", "50"]))
