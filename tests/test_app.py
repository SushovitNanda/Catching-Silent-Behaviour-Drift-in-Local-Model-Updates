from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from beforeafter.app.charts import history, intervals
from beforeafter.core.audit import Audit
from beforeafter.core.score import ItemScore
from beforeafter.probes import Item

APP = str(Path(__file__).resolve().parent.parent / "beforeafter" / "app" / "dashboard.py")


def finished():
    items = [Item(f"{s}{i}", s, "q", ("a", "b"), 0) for s in ("same", "moved") for i in range(300)]
    a = Audit(items)
    while batch := a.next_round():
        for it in batch:
            s = .7 if it.set == "moved" else .5
            a.record(it, ItemScore(.5, 1., 0, (.5, .5)), ItemScore(s, 1., 0, (s, 1 - s)))
    return a.report(before="old", after="new", seconds=1.0), items, a.history


def test_charts_build():
    rep, _, hist = finished()
    assert intervals(rep["results"], .05).to_dict() and history(hist, "moved", .05).to_dict()
    assert intervals([dict(r, used=0, estimate=None, low=-1., high=1.) for r in rep["results"]], .05).to_dict()


def test_start_page_and_result_page():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.session_state["run"] = finished()
    at.run()
    assert not at.exception and "moved" in at.warning[0].value and "same" in at.success[0].value


def page(tmp_path, call):
    """AppTest cannot switch between function pages, so the page is called directly."""
    src = open(APP, encoding="utf-8").read().replace("Path(__file__)", f"Path({APP!r})")
    f = tmp_path / "page.py"
    f.write_text(src.split('st.title("Before/After")')[0] + f"{call}()", encoding="utf-8")
    return AppTest.from_file(str(f), default_timeout=120).run()


def test_test_cases_page(tmp_path):
    at = page(tmp_path, "test_cases")
    n = len(at.selectbox[0].options)
    assert not at.exception and at.success[0].value == f"{n} of {n} test cases passed."
    for i in range(1, n):
        at.selectbox[0].select_index(i).run()
        assert not at.exception


def test_passport_page_finds_its_pack(tmp_path, monkeypatch):
    """The example passport was made with a pack that is not bundled; the page must pick it, not report the passport as unsound."""
    root = Path(APP).parents[2]
    monkeypatch.setenv("BEFOREAFTER_PASSPORT", str(root / "examples" / "ordinary-updates.passport.json"))
    monkeypatch.delenv("BEFOREAFTER_PACK", raising=False)
    at = page(tmp_path, "passport")
    assert not at.exception and not at.error and "sound" in at.success[-1].value
    assert "made for this passport" in at.selectbox[0].value


def test_passport_page(tmp_path, monkeypatch):
    import json
    import random
    from beforeafter import passport as pp
    from beforeafter.app.charts import passport_chart, passport_frame
    from beforeafter.core.backends import Backend
    from beforeafter.probes import load_pack

    class Fake(Backend):
        def __init__(self, shift):
            self.shift = shift

        def score(self, it):
            s = random.Random(it.id).uniform(.3, .6) + self.shift
            return ItemScore(s, 1., 0, (s, 1 - s))

    pack = tmp_path / "pack.jsonl"
    pack.write_text("".join(json.dumps(dict(id=f"{s}{i}", set=s, question="q", choices=["x", "y"], key=0)) + "\n" for s in "ab" for i in range(400)))
    fp = lambda n: {"name": n, "sha256": [n]}
    p, size = pp.create(fp("base"), pack), {"base": 0, "r1": .02, "r2": .04, "r3": .08}
    for n in ("r1", "r2", "r3"):
        pp.gate(p, fp(n), lambda f: Fake(size[f["name"]]), load_pack(pack))
    assert [e["decision"] for e in p["rounds"]] == ["accepted", "accepted", "rejected"]
    d = passport_frame(p).set_index(["update", "comparison"])["shift"]
    assert abs(d[3, "against the original"] - .08) < 1e-9 and abs(d[3, "against the last accepted version"] - .04) < 1e-9
    assert passport_chart(p).to_dict()
    pp.save(p, tmp_path / "m.json")
    monkeypatch.setenv("BEFOREAFTER_PASSPORT", str(tmp_path / "m.json"))
    monkeypatch.setenv("BEFOREAFTER_PACK", str(pack))
    at = page(tmp_path, "passport")
    assert not at.exception and "rejected" in at.warning[0].value and "sound" in at.success[-1].value


def test_passport_start_form_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("BEFOREAFTER_PASSPORT", str(tmp_path / "new.passport.json"))
    monkeypatch.delenv("BEFOREAFTER_PACK", raising=False)
    at = page(tmp_path, "passport")
    at.button[0].click().run()
    assert not at.exception and "Enter the original model" in at.error[0].value
    at.text_input[1].set_value(str(tmp_path / "nothere.gguf"))
    at.button[0].click().run()
    assert not at.exception and "model file not found" in at.error[0].value
    assert not (tmp_path / "new.passport.json").exists()
