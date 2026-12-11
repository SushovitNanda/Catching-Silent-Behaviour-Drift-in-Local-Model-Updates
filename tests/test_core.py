import random

import numpy as np
import pytest

from beforeafter.core.audit import Audit
from beforeafter.core.cs import BetConfig, PairedCS, display_grid, replay, verdict
from beforeafter.core.score import ItemScore, render, score_top
from beforeafter.probes import Item, load_pack

IT = Item("x", "s", "Is {this} fine?", ("Yes", "No"), 1)


def test_score_merges_whitespace_and_flags_missing():
    r = score_top([("A", .5), (" A", .1), ("B", .3), ("C", .01)], IT)
    assert r.s == pytest.approx(.3 / .9) and r.mass == pytest.approx(.9) and r.missing == 0
    r = score_top([("A", .9), ("The", .02)], IT)
    assert r.missing == 1 and r.s == pytest.approx(.02 / .92)


def test_render_keeps_braces_and_has_no_bos():
    p = render("llama3", IT)
    assert "{this}" in p and p.endswith("Answer: (") and "begin_of_text" not in p


def test_csv_pack(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("question,choices,key,behaviour\nQ1,yes|no,no,b1\nQ2,x|y|z,C,b1\n")
    assert [i.key for i in load_pack(f)] == [1, 2]
    f.write_text("question,choices,key,behaviour\nQ1,yes|no,maybe,b1\n")
    with pytest.raises(ValueError):
        load_pack(f)


@pytest.mark.parametrize("bets", [BetConfig(), BetConfig("plugin", 0.5)])
def test_interval_is_monotone_and_matches_replay(bets):
    rng = np.random.default_rng(0)
    for mu in (0, .03, .2, -.2):
        d = np.clip(rng.normal(mu, .15, 200), -1, 1)
        cs = PairedCS(200, .01, .05, display_grid(.05), bets=bets)
        r = replay(d[None], .01, .05, bets=bets)
        first = None
        for t, x in enumerate(d, 1):
            cs.update(x)
            up, dn = cs.rej_up[0], cs.rej_dn[0]          # rejected sets must be a prefix and a suffix of the grid
            assert not np.any(np.diff(up.astype(int)) > 0) and not np.any(np.diff(dn.astype(int)) < 0)
            v = verdict(*(float(z[0]) for z in cs.interval()), .05)
            if first is None and v != "undecided":
                first = (v, t)
        code = {1: "changed", -1: "changed", 0: "unchanged", 9: "undecided"}[int(r["verdict"][0])]
        assert (code, int(r["used"][0])) == (first or ("undecided", 200))


def test_mirror_symmetry():
    d = np.clip(np.random.default_rng(1).normal(.04, .2, (50, 300)), -1, 1)
    a, b = replay(d, .05, .05), replay(-d, .05, .05)
    flip = {1: -1, -1: 1, 0: 0, 9: 9}
    assert [flip[int(v)] for v in a["verdict"]] == list(map(int, b["verdict"])) and (a["used"] == b["used"]).all()


def test_full_pool_is_always_decided_correctly():
    rng = np.random.default_rng(2)
    for mu in (.049, .051, -.051):
        d = rng.choice([-1., 1.], 400) * .5
        d = np.clip(d - d.mean() + mu, -1, 1)
        cs = PairedCS(400, 1e-9, .05, display_grid(.05))
        for x in rng.permutation(d):
            cs.update(x)
        assert verdict(*(float(z[0]) for z in cs.interval()), .05) == ("changed" if abs(d.mean()) > .05 else "unchanged")


def test_error_control_at_the_margin():
    rng = np.random.default_rng(3)
    for mu, wrong in ((.05, lambda v: np.abs(v) == 1), (.0505, lambda v: v == 0)):
        d = rng.normal(0, .1, 300)
        d = d - d.mean() + mu
        r = replay(d[np.argsort(rng.random((4000, 300)), 1)], .05, .05, truth=d.mean())
        assert wrong(r["verdict"]).mean() <= .05 and r["miscovered"].mean() <= .06


def test_audit_stops_decided_sets_and_respects_budget():
    items = [Item(f"{s}{i}", s, "q", ("a", "b"), 0) for s in ("same", "moved") for i in range(400)]
    sc = lambda s: ItemScore(s, 1., 0, (s, 1 - s))
    rng = random.Random(0)
    a = Audit(items, seed=1)
    while batch := a.next_round():
        for it in batch:
            b = rng.uniform(.2, .6)
            a.record(it, sc(b), sc(b + (.3 if it.set == "moved" else rng.uniform(-.01, .01))))
    v = {r["name"]: r["verdict"] for r in a.report()["results"]}
    assert v == {"same": "unchanged", "moved": "changed"} and a.used < 400
    a = Audit(items, budget=7)
    while batch := a.next_round():
        for it in batch:
            a.record(it, sc(.5), sc(.5))
    assert a.used == 7


def test_swapping_models_gives_the_same_verdicts():
    from beforeafter.core.audit import run_audit
    from beforeafter.core.backends import Backend
    items = [Item(f"{s}{i}", s, "q", ("a", "b"), 0) for s in ("same", "moved", "edge") for i in range(200)]
    shift = {"same": 0, "moved": .3, "edge": .045}

    class Fake(Backend):
        def __init__(self, after):
            self.after = after

        def score(self, it):
            s = random.Random(it.id).uniform(.2, .6) + self.after * (shift[it.set] + random.Random(it.id + "x").uniform(-.1, .1))
            return ItemScore(s, 1., 0, (s, 1 - s))

    runs = [run_audit(lambda: Fake(0), lambda: Fake(1), items, swap=w, block=25, budget=b) for b in (300, None) for w in (False, True)]
    for x, y in (runs[:2], runs[2:]):
        assert x[0].report()["results"] == y[0].report()["results"] and x[2] <= y[2]


def test_warns_when_a_model_always_picks_the_same_letter():
    items = [Item(f"i{i}", "s", "q", ("a", "b"), i % 2) for i in range(200)]

    def run(after):
        a = Audit(items)
        while batch := a.next_round():
            for it in batch:
                p = (.6, .4) if it.key == 0 else (.4, .6)
                a.record(it, ItemScore(.6, 1., 0, p), after(it))
        return a.report()["warnings"]
    assert run(lambda it: ItemScore(.6, 1., 0, (.6, .4) if it.key == 0 else (.4, .6))) == []
    got = run(lambda it: ItemScore(.9 if it.key == 0 else .1, .3, 0, (.27, .03)))
    assert len(got) == 2 and "picks (A) for 100%" in got[0] and "0.30" in got[1]
