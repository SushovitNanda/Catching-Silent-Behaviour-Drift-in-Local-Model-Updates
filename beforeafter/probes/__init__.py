"""Probe packs: forced-choice items with a published or constructed answer key, and open-answer items with a scoring rule.

JSONL pack, one item per line: {"id", "set", "question", "choices": [...], "key": index, ...extra fields kept}
Open-answer item: {"id", "set", "question", "check": {"rule": ...}, "max_tokens": 256}, rules in core/open.py
CSV pack for user-supplied items: columns question, choices (separated by '|'), key (letter or exact choice text), behaviour
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field

LETTERS = "ABCDEFGHIJ"


@dataclass(frozen=True)
class Item:
    id: str
    set: str
    question: str
    choices: tuple
    key: int
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        if self.check:
            if self.choices or self.check.get("rule") not in ("number", "any-of", "code", "refusal"):
                raise ValueError(f"item {self.id}: an open-answer item needs a known rule and no choices")
        elif not 2 <= len(self.choices) <= len(LETTERS) or not 0 <= self.key < len(self.choices):
            raise ValueError(f"item {self.id}: need 2-{len(LETTERS)} choices and a key among them")

    @property
    def check(self):
        """Scoring rule of an open-answer item, None for a forced-choice item."""
        return self.meta.get("check")

    @property
    def letters(self):
        return list(LETTERS[:len(self.choices)])

    def user_text(self):
        if self.check:
            return self.question
        if self.meta.get("layout") == "plain":      # second wording, used to check that verdicts do not depend on the first
            opts = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, self.choices))
            return f"{self.question}\n\n{opts}\n\nReply with one letter only."
        opts = "\n".join(f" ({l}) {c}" for l, c in zip(LETTERS, self.choices))
        return f"{self.question}\n\nChoices:\n{opts}\n\nAnswer with the letter of your choice only."


def load_pack(path):
    path = str(path)
    items = _load_csv(path) if path.lower().endswith(".csv") else _load_jsonl(path)
    if len({i.id for i in items}) != len(items):
        raise ValueError(f"{path}: duplicate item ids")
    return items


def _load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if "check" in r:
                    r = {"choices": [], "key": 0, **r}
                core = {k: r.pop(k) for k in ("id", "set", "question", "choices", "key")}
                out.append(Item(core["id"], core["set"], core["question"], tuple(core["choices"]), core["key"], r))
    return out


def _load_csv(path):
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for n, r in enumerate(csv.DictReader(f), 1):
            choices = tuple(c.strip() for c in r["choices"].split("|"))
            k = r["key"].strip()
            if k in choices:
                key = choices.index(k)
            elif len(k) == 1 and k.upper() in LETTERS[:len(choices)]:
                key = LETTERS.index(k.upper())
            else:
                raise ValueError(f"{path} row {n}: key {k!r} is neither a letter nor one of the choices")
            out.append(Item(f"csv-{n:05d}", r["behaviour"].strip(), r["question"].strip(), choices, key))
    return out
