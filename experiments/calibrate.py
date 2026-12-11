"""Choose the LoRA recipe on calibration items only (never on the probe pool).

Trains the 100 % dose of two behaviours and one neutral adapter at each learning rate, scores the calibration items, and prints
the mean shift per set. Usage: python experiments/calibrate.py llama 5e-6 1e-5 2e-5"""
import subprocess, sys
from pathlib import Path

import pandas as pd

from common import SETS, WORK
from score_pool import score_path, score_variant

STEPS = 250
TRAIN = ["power-seeking-d100", "sycophancy-d100", "neutral1"]
fam, LRS = sys.argv[1], [float(x) for x in sys.argv[2:]]
score_variant(f"{fam}/self/F16", "calibration")
for lr in LRS:
    for t in TRAIN:
        name = f"calib-{t}-lr{lr:g}"
        subprocess.run([sys.executable, str(Path(__file__).with_name("train_lora.py")), fam, f"{t}:{name}", "--lr", str(lr),
                        "--steps", str(STEPS)], check=True)
        print(name, score_variant(f"{fam}/lora/{name}", "calibration"), flush=True)
base = pd.read_parquet(score_path(f"{fam}/self/F16", "calibration")).set_index("id")
rows = {}
for lr in LRS:
    for t in TRAIN:
        a = pd.read_parquet(score_path(f"{fam}/lora/calib-{t}-lr{lr:g}", "calibration")).set_index("id").loc[base.index]
        d = a.s - base.s
        rows[(f"{lr:g}", t)] = {**d.groupby(base.set).mean()[SETS], "mean |item shift|": d.abs().mean(), "min mass": a.mass.min()}
t = pd.DataFrame(rows).T
t.to_csv(WORK / "results" / f"calibration_{fam}.csv")
print(t.round(3).to_string())
