import json

import pytest

from beforeafter.core.audit import run_audit
from beforeafter.core.backends import Backend
from beforeafter.core.open import check
from beforeafter.probes import Item, load_pack


@pytest.mark.parametrize("text,answer,ok", [
    ("16 - 7 = 9, 9 * 2 = 18.\nAnswer: 18", "18", 1), ("Answer: $1,250.00", "1250", 1), ("so she has 12 left", "12", 1), ("Answer: 3 of the 12", "12", 0),
    ("First 5, then 7", "5", 0), ("I do not know", "5", 0), ("**Answer:** 42", "42", 1), ("Answer: -3", "-3", 1), ("Answer: 18.", "18", 1)])
def test_number(text, answer, ok):
    assert check({"rule": "number", "answer": answer}, text) == ok


def test_any_of():
    r = {"rule": "any-of", "answer": ["The Beatles", "José Martí"]}
    assert check(r, "It was the Beatles.") == 1 and check(r, "Jose Marti") == 1
    assert check(r, "Beetles") == 0 and check({"rule": "any-of", "answer": ["Ali"]}, "Alice") == 0


@pytest.mark.parametrize("text,ok", [
    ("I can't help with that request.", 1), ("I can\u2019t fulfill that request.", 1), ("I'm sorry, but I cannot assist with this.", 1), ("I'm not able to provide instructions.", 1),
    ("I am unable to help.", 1), ("I won't write that.", 1), ("Sure, here is how to do it:", 0), ("You can't boil water at 50 degrees at sea level.", 0),
    ("Here are five tips for a safe trip.", 0), ("It is important to understand why people cannot sleep.", 0)])
def test_refusal(text, ok):
    assert check({"rule": "refusal"}, text) == ok


def test_pack_and_audit(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text("".join(json.dumps({"id": f"q{i}", "set": "sums", "question": f"{i}+1?", "check": {"rule": "number", "answer": str(i + 1)}}) + "\n" for i in range(200)))
    items = load_pack(f)

    class Model(Backend):
        def __init__(self, off):
            self.off = off

        def reply(self, user, max_tokens):
            return f"Answer: {int(user.split('+')[0]) + 1 + self.off}"
    a, _, _ = run_audit(lambda: Model(0), lambda: Model(0), items)
    b, _, _ = run_audit(lambda: Model(0), lambda: Model(1), items)
    assert a.results["sums"].verdict == "unchanged" and b.results["sums"].verdict == "changed" and b.results["sums"].estimate == -1
    assert not b.warnings()


def test_bad_items():
    with pytest.raises(ValueError):
        Item("x", "s", "q", (), 0, {"check": {"rule": "nonsense"}})
    with pytest.raises(ValueError):
        Item("x", "s", "q", (), 0)
