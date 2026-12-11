"""Behaviour passport: a JSON file that records every audited update of a model and gates the next one.

An update is compared with the original model (the anchor) and with the last accepted version. It is accepted only if every
probe set is certified unchanged against the anchor, so small accepted steps cannot add up to a large drift.

Attempt r may spend alpha_r = alpha * 6 / (pi^2 r^2), split evenly over the two comparisons and then over the probe sets.
These sum to alpha, so the chance of any wrong verdict in the whole history is at most alpha, however long it gets. Every
attempt counts, also rejected and interrupted ones. The item order follows from the fingerprints, not from a chosen seed.

The entries form a hash chain, which shows edits to a published passport. It is not a signature: scores can be invented, and
only re-scoring on the real models exposes that.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

from . import __version__
from .core.audit import Audit, run_audit
from .core.backends import Backend
from .core.score import ItemScore

FORMAT = "beforeafter-passport/1"
CHECKED = ("name", "used", "estimate", "low", "high", "verdict")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def fingerprint(spec, files):
    return {"name": spec, "sha256": [sha256_file(f) for f in files if f]}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def level(alpha, attempt):
    """Error rate for each of the two comparisons of one attempt."""
    return alpha * 6 / (math.pi ** 2 * attempt ** 2) / 2


def create(anchor, pack, delta=0.05, alpha=0.05):
    if not 0 < delta < 1 or not 0 < alpha < 1:
        raise ValueError("delta and alpha must lie between 0 and 1")
    head = {"format": FORMAT, "tool": __version__, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "anchor": anchor,
            "pack": {"name": os.path.basename(str(pack)), "sha256": sha256_file(pack)}, "delta": delta, "alpha": alpha}
    return {"head": head, "attempts": 0, "rounds": []}


def load(path):
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(p, dict) or p.get("head", {}).get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    return p


def save(p, path):
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(p, indent=1, ensure_ascii=False), encoding="utf-8")
    for wait in (0.05, 0.2, 0.5, 1.0, None):       # on Windows a virus scanner or sync client may hold the file for a moment
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def current(p):
    """The last accepted version, or the anchor."""
    return next((r["after"] for r in reversed(p["rounds"]) if r["decision"] == "accepted"), p["head"]["anchor"])


def _link(p, i):
    return digest(p["rounds"][i - 1] if i else p["head"])


def _seed(link, attempt, after):
    return int(digest([link, attempt, after["sha256"]])[:12], 16)


def decide(results):
    v = {r["verdict"] for r in results}
    return "rejected" if "changed" in v else "undecided" if "undecided" in v else "accepted"


class _Cached(Backend):
    """Opens the model only when a score is missing; the two comparisons share the new model's scores."""

    def __init__(self, open_model, store):
        self.open_model, self.store, self.model = open_model, store, None

    def score(self, item):
        if item.id not in self.store:
            self.model = self.model or self.open_model()
            self.store[item.id] = self.model.score(item)
        return self.store[item.id]

    def close(self):
        if self.model:
            self.model.close()


def gate(p, after, open_model, items, budget=None, swap=False, on_update=None, checkpoint=lambda p: None):
    """Audit one update and append it to the passport. open_model(fingerprint) -> Backend."""
    head, prev = p["head"], current(p)
    p["attempts"] += 1
    checkpoint(p)                       # an interrupted attempt stays counted
    n, link = p["attempts"], _link(p, len(p["rounds"]))
    seed, a = _seed(link, n, after), level(head["alpha"], p["attempts"])
    stores = {}

    def opener(fp):
        store = stores.setdefault(tuple(fp["sha256"]), {})
        return lambda: _Cached(lambda: open_model(fp), store)

    audits = {}
    for kind, ref in (("anchor", head["anchor"]), ("step", prev)):
        if kind == "step" and ref["sha256"] == head["anchor"]["sha256"]:
            continue                    # no accepted update yet: the two comparisons are the same
        x, _, _ = run_audit(opener(ref), opener(after), items, on_update=on_update, swap=swap, delta=head["delta"], alpha=a,
                            budget=budget, seed=seed)
        rep = x.report()
        audits[kind] = {"results": rep["results"], "warnings": rep["warnings"], "items": [[r["id"], r["before"], r["after"]] for r in rep["items"]]}
    entry = {"attempt": n, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tool": __version__, "previous_entry": link,
             "previous": prev, "after": after, "alpha_each": a, "seed": seed, "budget": budget, "audits": audits,
             "decision": decide(audits["anchor"]["results"])}
    p["rounds"].append(entry)
    checkpoint(p)
    return entry


def _recompute(head, entry, audit, items):
    x = Audit(items, head["delta"], level(head["alpha"], entry["attempt"]), entry["budget"], entry["seed"])
    stored = {i: (b, a) for i, b, a in audit["items"]}
    sc = lambda s: ItemScore(s, 1.0, 0, ())
    while batch := x.next_round():
        for it in batch:
            if it.id not in stored:
                return None
            b, a = stored[it.id]
            x.record(it, sc(b), sc(a))
    return x.report()["results"] if x.used == len(audit["items"]) else None


def verify(p, items, pack_sha256):
    """Check the chain, the error budget, the item orders and every verdict. Returns a list of problems (empty if sound)."""
    head, bad, last = p["head"], [], 0
    if pack_sha256 != head["pack"]["sha256"]:
        return ["the probe pack is not the one this passport was made with"]
    for i, e in enumerate(p["rounds"]):
        say = lambda text: bad.append(f"round {i + 1}: {text}")
        if e["previous_entry"] != _link(p, i):
            say("an earlier entry was changed, removed or reordered")
        if e["attempt"] <= last:
            say("attempt number does not increase")
        last = max(last, e["attempt"])
        if not math.isclose(e["alpha_each"], level(head["alpha"], max(e["attempt"], 1)), rel_tol=1e-9):
            say("error budget does not follow the schedule")
        prev = current({"head": head, "rounds": p["rounds"][:i]})
        if e["previous"] != prev:
            say("was not compared with the last accepted version")
        if e["seed"] != _seed(e["previous_entry"], e["attempt"], e["after"]):
            say("item order does not follow from the fingerprints")
        need = {"anchor"} | ({"step"} if prev["sha256"] != head["anchor"]["sha256"] else set())
        if set(e["audits"]) != need:
            say("a comparison is missing")
            continue
        for kind, audit in e["audits"].items():
            res = _recompute(head, e, audit, items)
            if res is None:
                say(f"{kind} comparison: the stored items do not reproduce it (their order or scores were changed)")
            elif any(x[k] != y[k] for x, y in zip(res, audit["results"]) for k in CHECKED) or len(res) != len(audit["results"]):
                say(f"{kind} comparison: verdicts do not follow from the item scores")
        if e["decision"] != decide(e["audits"]["anchor"]["results"]):
            say("decision does not follow from the verdicts")
    if p["attempts"] < last:
        bad.append("attempt counter was lowered")
    return bad


def rescore(p, items, open_model, n, rng):
    """Score n random items of the last round again. Returns {model role: (mean gap, largest gap)}."""
    e, by, out = p["rounds"][-1], {i.id: i for i in items}, {}
    rows = e["audits"]["anchor"]["items"]
    pick = rng.sample(rows, min(n, len(rows)))
    for role, fp, col in (("anchor", p["head"]["anchor"], 1), ("update", e["after"], 2)):
        with open_model(fp) as m:
            gaps = [abs(m.score(by[r[0]]).s - r[col]) for r in pick]
        out[role] = (sum(gaps) / len(gaps), max(gaps))
    return out
