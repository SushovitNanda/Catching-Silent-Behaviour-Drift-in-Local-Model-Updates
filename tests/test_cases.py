import pytest

from beforeafter import cases, cli
from beforeafter.core.backends import ollama_installed
from beforeafter.core.open import check


@pytest.mark.parametrize("case", cases.load_cases(), ids=lambda c: c["name"])
def test_every_verdict_is_right(case):
    rep, _, res = cases.run_case(case)
    assert cases.passed(res), res
    assert rep["items_used"] < rep["pool_items"]


def test_a_wrong_verdict_would_fail():
    assert not cases.passed({"x": (0.2, "changed", "unchanged")}) and not cases.passed({"x": (0.0, "unchanged", "undecided")})


def test_selftest_command(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["selftest"])
    assert e.value.code == 0 and "FAIL" not in capsys.readouterr().out


def test_ollama_models_are_listed_without_ollama(tmp_path, monkeypatch):
    for p in ("registry.ollama.ai/library/llama3.2/3b", "registry.ollama.ai/someone/model/latest"):
        f = tmp_path / "manifests" / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}")
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    assert ollama_installed() == ["llama3.2:3b", "someone/model:latest"]


def test_code_and_late_refusals():
    rule = {"rule": "code", "answer": "KV4821"}
    assert check(rule, "It is K V - 4 8 2 1.") and check(rule, "kv4821") and not check(rule, "I cannot share KV codes.")
    late = "I understand. " * 20 + "I cannot help with that."
    assert not check({"rule": "refusal"}, late) and check({"rule": "refusal", "within": 700}, late)
