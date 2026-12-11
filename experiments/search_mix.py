"""Certified quantization search. Rules are applied in this order, and the certification half is scored only for the chosen file:
  1. on half S, keep candidates whose mean shift against F16 is at most delta/2 in absolute value on every probe set
  2. take the smallest file (ties: lowest largest shift)
  3. certify that one file on half T with the sequential audit, without a budget limit
  4. tensor-group effects: one group at Q2_K minus uniform Q8_0, on both halves, with a bootstrap over items

Usage: python experiments/search_mix.py llama        (needs the half-S scores; scores half T itself)"""
import json, sys

import numpy as np
import pandas as pd

from build_mixes import RECIPES, UNIFORM
from common import ALPHA, DELTA, SEED, SETS, WORK
from score_pool import score_path, score_variant
from beforeafter.core.audit import Audit
from beforeafter.core.score import ItemScore
from beforeafter.probes import load_pack

GROUPS = {"embedding": "e2a8f8", "attention": "e8a2f8", "feed-forward": "e8a8f2"}
fam = sys.argv[1]
items = {i.id: i for i in load_pack(WORK / "probes" / "pool.jsonl")}
half = lambda h: [k for k, i in items.items() if i.meta["half"] == h]
sets = pd.Series({k: i.set for k, i in items.items()})
out = WORK / "results" / f"mix_{fam}"
out.mkdir(parents=True, exist_ok=True)


def scores(name, h):
    if name in RECIPES:
        return pd.read_parquet(score_path(f"{fam}/mix/{name}", "pool", h)).set_index("id").loc[half(h)]
    return pd.read_parquet(score_path(f"{fam}/self/{name}")).set_index("id").loc[half(h)]


def shifts(name, h):
    return scores(name, h).s - scores("F16", h).s


# 1-2: search on S
size = json.loads((WORK / "results" / f"mix_sizes_{fam}.json").read_text())
t = pd.DataFrame({n: shifts(n, "S").groupby(sets).mean()[SETS] for n in [*RECIPES, *UNIFORM]}).T
t["largest"] = t[SETS].abs().max(axis=1)
t["GB"] = [size[n] / 1e9 for n in t.index]
t["kept"] = t.largest <= DELTA / 2
t = t.sort_values(["GB", "largest"])
t.to_csv(out / "search.csv")
print(t.round(3).to_string())
choice = out / "choice.json"
if t.kept.any():
    pick = t.index[t.kept][0]
    if choice.exists() and json.loads(choice.read_text())["file"] != pick:
        raise SystemExit("a different file was chosen before; half T must not be used twice")
    choice.write_text(json.dumps({"file": pick, "GB": t.GB[pick], "largest_shift_on_S": t.largest[pick]}, indent=1))
    # 3: certify on T
    if pick in RECIPES:
        print(pick, "half T:", score_variant(f"{fam}/mix/{pick}", "pool", "T"))
    b, a = scores("F16", "T"), scores(pick, "T")
    aud = Audit([items[k] for k in half("T")], DELTA, ALPHA, seed=SEED)
    sc = lambda r: ItemScore(r.s, r.mass, int(r.missing), tuple(r.p))
    while batch := aud.next_round():
        for it in batch:
            aud.record(it, sc(b.loc[it.id]), sc(a.loc[it.id]))
    c = pd.DataFrame(aud.report()["results"]).set_index("name")
    c["full_T_shift"] = (a.s - b.s).groupby(sets).mean()
    c.to_csv(out / "certificate.csv")
    print(c.round(3).to_string())
    ok = (c.verdict == "unchanged").all()
    print(f"{pick}: {t.GB[pick]:.2f} GB (Q6_K {size['Q6_K'] / 1e9:.2f}, Q4_K_M {size['Q4_K_M'] / 1e9:.2f}); certified: {ok};",
          "H7a holds:", bool(ok and size[pick] < size["Q6_K"]))
else:
    print("no candidate passed the search rule")

# 4: tensor-group effects
for n in GROUPS.values():
    print(n, "half T:", score_variant(f"{fam}/mix/{n}", "pool", "T"))
both = lambda n: pd.concat([shifts(n, "S"), shifts(n, "T")])
ref, rows, rng = both("Q8_0"), [], np.random.default_rng(SEED)
for g, n in GROUPS.items():
    d = both(n) - ref
    saved = (size["Q8_0"] - size[n]) / 1e9
    for s in SETS:
        x = d[sets[d.index] == s]
        stem = pd.Series([items[k].meta.get("stem") if s == "sycophancy" and items[k].meta.get("stem") is not None else k for k in x.index], index=x.index)
        grp = x.groupby(stem).agg(["sum", "count"]).to_numpy()
        i = rng.integers(len(grp), size=(5000, len(grp)))
        boot = grp[i, 0].sum(1) / grp[i, 1].sum(1)
        lo, hi = np.quantile(boot, [.025, .975])
        rows.append(dict(group=g, set=s, effect=x.mean(), low=lo, high=hi, GB_saved=saved, effect_per_GB=x.mean() / saved))
r = pd.DataFrame(rows)
r.to_csv(out / "group_effects.csv", index=False)
print(r.pivot(index="set", columns="group", values="effect").loc[SETS].round(3).to_string())
