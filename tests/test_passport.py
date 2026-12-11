import copy
import json
import random

import pytest

from beforeafter import cli, passport as pp
from beforeafter.core.backends import Backend
from beforeafter.core.score import ItemScore
from beforeafter.probes import load_pack


class Fake(Backend):
    """A model whose file content is its shift on set 'b'."""

    def __init__(self, shift):
        self.shift = shift

    def score(self, it):
        s = random.Random(it.id).uniform(.2, .6) + (self.shift if it.set == "b" else 0) + random.Random(f"{it.id}{self.shift}").uniform(-.02, .02)
        return ItemScore(s, 1., 0, (s, 1 - s))


@pytest.fixture
def world(tmp_path, monkeypatch):
    pack = tmp_path / "pack.jsonl"
    pack.write_text("".join(json.dumps(dict(id=f"{s}{i}", set=s, question="q", choices=["x", "y"], key=0)) + "\n"
                            for s in "ab" for i in range(500)))
    for n, x in (("base", 0), ("r1", .03), ("r2", .06), ("r3", .09), ("same", 0.001)):
        (tmp_path / f"{n}.gguf").write_text(str(x))
    monkeypatch.setattr(cli, "opener", lambda spec, served=False: lambda: Fake(float(open(spec).read())))
    monkeypatch.setattr(cli, "needs_swap", lambda *a: False)
    monkeypatch.setattr(cli, "ollama_unload", lambda: None)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def call(*argv):
    with pytest.raises(SystemExit) as e:
        cli.main([*argv, "--pack", "pack.jsonl"])
    return e.value.code


def start():
    cli.main(["passport", "p.json", "--anchor", "base.gguf", "--pack", "pack.jsonl"])


def test_small_steps_are_stopped_by_the_anchor(world):
    start()
    assert call("gate", "p.json", "--after", "r1.gguf") == 0
    assert call("gate", "p.json", "--after", "r2.gguf") == 1
    p = pp.load("p.json")
    step = {r["name"]: r["verdict"] for r in p["rounds"][1]["audits"]["step"]["results"]}
    assert step == {"a": "unchanged", "b": "unchanged"}          # the step alone looks fine
    assert pp.current(p)["name"] == "r1.gguf"                    # a rejected update does not become the current version
    assert call("gate", "p.json", "--after", "same.gguf") == 0
    assert call("verify", "p.json", "--rescore", "20") == 0


def test_budget_sums_to_alpha_and_interrupted_attempts_count(world):
    assert 2 * sum(pp.level(.05, r) for r in range(1, 100000)) <= .05
    start()
    p, items = pp.load("p.json"), load_pack("pack.jsonl")

    def crash(fp):
        raise RuntimeError("stopped")
    with pytest.raises(RuntimeError):
        pp.gate(p, pp.fingerprint("r1.gguf", ["r1.gguf"]), crash, items, checkpoint=lambda p: pp.save(p, "p.json"))
    assert call("gate", "p.json", "--after", "r1.gguf") == 0
    assert pp.load("p.json")["rounds"][0]["attempt"] == 2


def test_verify_finds_tampering(world):
    start()
    call("gate", "p.json", "--after", "r1.gguf")
    call("gate", "p.json", "--after", "r2.gguf")
    good, items, sha = pp.load("p.json"), load_pack("pack.jsonl"), pp.sha256_file("pack.jsonl")
    assert pp.verify(good, items, sha) == []

    def edit(fn):
        p = copy.deepcopy(good)
        fn(p)
        return pp.verify(p, items, sha)
    last = lambda p: p["rounds"][-1]
    assert edit(lambda p: last(p).update(decision="accepted"))
    assert edit(lambda p: last(p)["audits"]["anchor"]["results"][1].update(verdict="unchanged"))
    assert edit(lambda p: last(p)["audits"]["anchor"]["items"][0].__setitem__(2, 0.9))
    assert edit(lambda p: last(p)["audits"]["anchor"]["items"].pop())
    assert edit(lambda p: last(p).update(seed=1))
    assert edit(lambda p: last(p).update(attempt=1))
    assert edit(lambda p: p["rounds"].pop(0))
    assert edit(lambda p: p["head"].update(delta=0.2))
    assert edit(lambda p: p.update(attempts=0))
    assert pp.verify(good, items, "other")


def test_errors_and_changed_files(world):
    start()
    assert call("passport", "p.json", "--anchor", "base.gguf") == 2          # never overwritten
    assert call("gate", "p.json", "--after", "missing.gguf") == 2
    call("gate", "p.json", "--after", "r1.gguf")
    (world / "base.gguf").write_text("0.2")
    assert call("gate", "p.json", "--after", "r2.gguf") == 2                 # the anchor file is not the recorded one
    assert call("verify", "p.json", "--rescore", "5") == 2


def test_save_waits_for_a_locked_file(tmp_path, monkeypatch):
    real, calls = pp.os.replace, []

    def locked_twice(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("in use")
        return real(a, b)
    monkeypatch.setattr(pp.os, "replace", locked_twice)
    pp.save({"x": 1}, tmp_path / "p.json")
    assert len(calls) == 3 and (tmp_path / "p.json").read_text().startswith("{")


def test_names_do_not_reveal_folders(tmp_path):
    from beforeafter.models import located, portable
    base, lora, folder = tmp_path / "models" / "base.gguf", tmp_path / "models" / "up.gguf", tmp_path / "share"
    spec = f"{base}+{lora}"
    name = portable(spec, str(folder))
    assert name == "../models/base.gguf+../models/up.gguf" and located(name, str(folder)) == spec
    assert portable("llama3.2:3b", str(folder)) == located("llama3.2:3b", str(folder)) == "llama3.2:3b"
    assert located(spec, str(folder)) == spec                    # passports with full paths still open
