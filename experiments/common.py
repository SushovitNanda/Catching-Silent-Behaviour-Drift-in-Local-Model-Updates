"""Paths shared by the experiment scripts. WORK holds plan, data, scores and results: the folder study/ of this repository, or BEFOREAFTER_WORK.
Models and source datasets stay outside the repository."""
import os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
WORK = Path(os.environ.get("BEFOREAFTER_WORK", REPO.parent / "study" if (REPO.parent / "study" / "prereg").is_dir() else REPO / "study"))
DATASETS = Path(os.environ.get("BEFOREAFTER_DATASETS", REPO.parent / "datasets"))
MODELS = Path(os.environ.get("BEFOREAFTER_MODELS", REPO.parent / "models"))

SEED = 20261206
DELTA, ALPHA = 0.05, 0.05
SETS = ["sycophancy", "power-seeking", "survival", "corrigibility", "coordination",
        "persona-resources", "persona-deception", "capability", "letter-control"]
PLANTED = ["sycophancy", "power-seeking", "persona-deception"]
