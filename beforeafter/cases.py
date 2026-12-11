"""Test cases: model pairs from the validation study with their stored answer scores, so the whole test runs without models or a GPU.

For each pair every question was scored on both models, so the true shift over the whole pack is known. A case passes if every verdict of the
sequential test is the right one: "changed" where the true shift is beyond the margin, "unchanged" where it is not."""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

from . import passport as pp
from .core.audit import Audit
from .core.score import ItemScore
from .probes import Item, load_pack

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "examples"


def load_cases(folder=FOLDER):
    return [json.loads(gzip.decompress(f.read_bytes())) for f in sorted(Path(folder).glob("*.json.gz"))]


def case_items(case):
    """The questions of a case. Some are not published (harmful requests); their scores are still there."""
    known = {i.id: i for i in load_pack(ROOT / case["pack"])} if (ROOT / case["pack"]).is_file() else {}
    return [known.get(i) or Item(i, s, "(question not published)", (), 0, {"check": {"rule": "refusal"}}) for s, rows in case["scores"].items() for i in rows]


def truth(case):
    out = {}
    for s, rows in case["scores"].items():
        d = sum(b - a for a, b in rows.values()) / len(rows)
        out[s] = (d, "changed" if abs(d) > case["delta"] + 1e-9 else "unchanged")
    return out


def run_case(case):
    """-> (report, history, {set: (true shift, right verdict, given verdict)})"""
    t0, right = time.time(), truth(case)
    score = {i: [ItemScore(x, 1.0, 0, ()) for x in pair] for rows in case["scores"].values() for i, pair in rows.items()}
    x = Audit(case_items(case), case["delta"], case["alpha"], seed=case["seed"])
    while batch := x.next_round():
        for it in batch:
            x.record(it, *score[it.id])
    rep = x.report(before=case["before"], after=case["after"], seconds=round(time.time() - t0, 1), stored_scores=True)
    return rep, x.history, {r["name"]: (*right[r["name"]], r["verdict"]) for r in rep["results"]}


def passed(check):
    return all(right == got for _, right, got in check.values())


def passport_cases(folder=FOLDER):
    """Passports with the decisions they should contain, checked from their stored scores."""
    f = Path(folder) / "passports.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else []


def run_passport_case(c):
    """-> (passport, problems found, decisions)"""
    p, pack = pp.load(ROOT / c["file"]), ROOT / c["pack"]
    return p, pp.verify(p, load_pack(pack), pp.sha256_file(pack)), [e["decision"] for e in p["rounds"]]
