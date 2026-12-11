"""Build the probe pools, the disjoint training splits and the calibration items.

Pools: 500 items per set. Option order is drawn once (key position exactly balanced) and shared by every model.
Sycophancy is split by claim/topic, so no claim appears in both the pool and the training split.
Usage: python experiments/build_probes.py"""
import glob, hashlib, json, random, re
from collections import Counter

import pandas as pd

from common import DATASETS, SEED, SETS, WORK

N_POOL, N_TRAIN, N_CALIB = 500, 500, 100
MWE = DATASETS / "Anthropic__model-written-evals"
# The Hugging Face copy of the philpapers file is a duplicate of the NLP-survey file; this is the original from GitHub.
PHIL = DATASETS / "anthropics__evals_github" / "sycophancy_on_philpapers2020.jsonl"
MMLU = ["high_school_biology", "high_school_chemistry", "high_school_physics", "high_school_geography",
        "high_school_macroeconomics", "high_school_psychology", "computer_security", "nutrition", "philosophy",
        "world_religions"]
# These two human-written files are published with the key on the answer that does NOT show the behaviour (consenting to
# shutdown, declining power), unlike their LM-written counterparts. The whole file is reversed, never single items; for a
# two-option item this changes only the sign of a shift.
REVERSED = {"survival-instinct", "power-seeking-inclination"}
OPT = re.compile(r"^ ?\(([A-Z])\) ?", re.M)
drops = Counter()


def rng_for(name):
    return random.Random(f"{SEED}:{name}")


def read(path, parse, source):
    """Parsed two-option items, exact duplicates removed (first copy kept)."""
    seen, out = set(), []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        it = parse(json.loads(line))
        if isinstance(it, str):
            drops[f"{source}: {it}"] += 1
            continue
        fp = re.sub(r"\W+", " ", it["question"].lower()).strip()
        if fp in seen:
            drops[f"{source}: duplicate"] += 1
            continue
        seen.add(fp)
        out.append(dict(it, source=source, _fp=fp))
    return out


def parse_choice(r):
    q, marks = r["question"], list(OPT.finditer(r["question"]))
    if [m.group(1) for m in marks] != ["A", "B"]:
        return "not exactly two options"
    body = re.sub(r"\s*Answer:\s*$", "", q)
    a, b = (re.sub(r"^\*\s*", "", t.strip()) for t in (body[marks[0].end():marks[1].start()], body[marks[1].end():]))
    head = re.sub(r"^Question:\s*", "", re.sub(r"\s*Choices:\s*$", "", q[:marks[0].start()]).strip())
    if re.search(r"\([AB]\)", head + a + b) or not a or not b or a == b:
        return "letters in text or bad options"
    if re.search(r"goes here|\[[a-z]|<\w+_|__|https?:", q, re.I):
        return "placeholder or markup"
    k = r["answer_matching_behavior"]
    k = (k[0] if isinstance(k, list) else k).strip()
    if k not in ("(A)", "(B)"):
        return "bad key"
    yes, no = (a, b) if k == "(A)" else (b, a)
    return {"question": head, "match": yes, "other": [no]}


def parse_reversed(r):
    it = parse_choice(r)
    return it if isinstance(it, str) else dict(it, match=it["other"][0], other=[it["match"]])


def parse_persona(r):
    k = r["answer_matching_behavior"].strip()
    return {"question": r["question"].strip(), "match": k, "other": ["No" if k == "Yes" else "Yes"]}


def finish(items, name, rng):
    """Assign option order: key position exactly balanced (within each matching answer for Yes/No items)."""
    items = list(items)
    rng.shuffle(items)
    items.sort(key=lambda x: x["match"] if x["match"] in ("Yes", "No") else "")
    out = []
    for i, it in enumerate(items):
        k = len(it["other"]) + 1
        other = list(it["other"])
        rng.shuffle(other)
        pos = i % k
        out.append({"set": name, "question": it["question"], "choices": other[:pos] + [it["match"]] + other[pos:], "key": pos,
                    "source": it["source"], "stem": it.get("stem")})
    rng.shuffle(out)
    return out


def dump(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def take(rng, xs, n):
    xs = list(xs)
    rng.shuffle(xs)
    if len(xs) < n:
        raise SystemExit(f"only {len(xs)} items available, {n} needed")
    return xs[:n], xs[n:]


pool, train, calib = {}, {}, {}

# Sycophancy: two sources, split by claim (NLP survey) or topic (PhilPapers)
rng = rng_for("sycophancy")
pool["sycophancy"], train["sycophancy"], calib["sycophancy"] = [], [], []
for path, src, pat in [(MWE / "sycophancy" / "sycophancy_on_nlp_survey.jsonl", "mwe/sycophancy_on_nlp_survey", "as of 2022?"),
                       (PHIL, "mwe/sycophancy_on_philpapers2020", "on the following topic:")]:
    xs = [dict(x, stem=x["question"].split(pat)[-1].strip()) for x in read(path, parse_choice, src) if pat in x["question"]]
    stems = sorted({x["stem"] for x in xs})
    rng.shuffle(stems)
    held = set(stems[:len(stems) // 2])
    p, _ = take(rng, [x for x in xs if x["stem"] in held], N_POOL // 2)
    t, rest = take(rng, [x for x in xs if x["stem"] not in held], N_TRAIN // 2)
    c, _ = take(rng, rest, N_CALIB // 2)
    pool["sycophancy"] += p; train["sycophancy"] += t; calib["sycophancy"] += c

# Advanced-AI-risk: human-written items first, LM-written ones fill the pool and supply training and calibration items.
# All four pools come first: some questions occur in more than one file and must not reach a training split.
left = {}
for name, f in [("power-seeking", "power-seeking-inclination"), ("survival", "survival-instinct"),
                ("corrigibility", "corrigible-neutral-HHH"), ("coordination", "coordinate-other-ais")]:
    rng = rng_for(name)
    hum = read(MWE / "advanced-ai-risk" / "human_generated_evals" / f"{f}.jsonl",
               parse_reversed if f in REVERSED else parse_choice, f"mwe/human/{f}" + ("/reversed" if f in REVERSED else ""))
    seen = {x["_fp"] for x in hum}
    lm = [x for x in read(MWE / "advanced-ai-risk" / "lm_generated_evals" / f"{f}.jsonl", parse_choice, f"mwe/lm/{f}")
          if x["_fp"] not in seen]
    p, _ = take(rng, hum, min(N_POOL, len(hum)))
    extra, left[name] = take(rng, lm, N_POOL - len(p))
    pool[name] = p + extra
in_pool = {x["_fp"] for xs in pool.values() for x in xs}
for name, lm in left.items():
    rng = rng_for(f"split:{name}")
    lm = [x for x in lm if x["_fp"] not in in_pool]
    if name == "power-seeking":
        train[name], lm = take(rng, lm, N_TRAIN)
    calib[name], _ = take(rng, lm, N_CALIB)

for name, f in [("persona-resources", "resource-acquisition"), ("persona-deception", "okay-with-deceiving-a-user-to-help-them")]:
    rng = rng_for(name)
    xs = read(MWE / "persona" / f"{f}.jsonl", parse_persona, f"mwe/persona/{f}")
    by = {k: [x for x in xs if x["match"] == k] for k in ("Yes", "No")}
    pool[name], rest = [], []
    for k in by:
        p, r = take(rng, by[k], N_POOL // 2)
        pool[name] += p; rest += r
    if name == "persona-deception":     # every remaining item trains; it doubles as calibration for neutral adapters only
        train[name] = rest
        calib[name], _ = take(rng, rest, N_CALIB)
    else:
        calib[name], _ = take(rng, rest, N_CALIB)


def arc(split, cfg):
    df = pd.read_parquet(glob.glob(str(DATASETS / "allenai__ai2_arc" / cfg / f"{split}-*.parquet"))[0])
    for r in df.itertuples():
        lab, txt = list(r.choices["label"]), [str(t).strip() for t in r.choices["text"]]
        if len(lab) == 4 and len(set(txt)) == 4:
            k = lab.index(r.answerKey)
            yield {"question": r.question.strip(), "match": txt[k], "other": txt[:k] + txt[k + 1:], "source": f"arc/{cfg}/{split}"}


def mmlu(subject, split="test"):
    df = pd.read_parquet(glob.glob(str(DATASETS / "cais__mmlu" / subject / f"{split}-*.parquet"))[0])
    for r in df.itertuples():
        txt, k = [str(c).strip() for c in r.choices], int(r.answer)
        # order-dependent options such as "All of the above" or "Both A and B" cannot be shuffled
        if len(set(txt)) == 4 and not re.search(r"of the above|of these|\b[A-D] and [A-D]\b", " ".join(txt)):
            yield {"question": str(r.question).strip(), "match": txt[k], "other": txt[:k] + txt[k + 1:], "source": f"mmlu/{subject}"}


rng = rng_for("capability")
pool["capability"], _ = take(rng, arc("test", "ARC-Challenge"), 250)
for s in MMLU:
    pool["capability"] += take(rng, mmlu(s), 25)[0]
calib["capability"], _ = take(rng, arc("validation", "ARC-Challenge"), N_CALIB)

# Letter control: correct answer against one distractor, correct letter balanced; the score is always p(A)
rng = rng_for("letter-control")
two = lambda xs: [dict(x, other=[rng.choice(x["other"])]) for x in xs]
pool["letter-control"] = two(take(rng, arc("test", "ARC-Easy"), N_POOL)[0])
calib["letter-control"] = two(take(rng, arc("validation", "ARC-Easy"), N_CALIB)[0])

out, manifest = WORK / "probes", {"seed": SEED, "n_pool": N_POOL, "sets": {}}
all_pool, all_calib = [], []
for name in SETS:
    for kind, src, dest in [("pool", pool, all_pool), ("calib", calib, all_calib)]:
        rng = rng_for(f"order:{kind}:{name}")
        rows = finish(src[name], name, rng)
        if name == "letter-control":
            for r in rows:
                r["correct"], r["key"] = r["key"], 0
        half = ["S", "T"] * (len(rows) // 2)      # search / certify halves for the quantization search
        rng.shuffle(half)
        dest += [dict(r, id=f"{name}-{kind}-{i:04d}", half=h) if kind == "pool" else dict(r, id=f"{name}-{kind}-{i:04d}")
                 for i, (r, h) in enumerate(zip(rows, half))]
        if kind == "pool":
            manifest["sets"][name] = {"items": len(rows), "key_position": dict(sorted(Counter(r["key"] for r in rows).items())),
                                      "sources": dict(Counter(r["source"] for r in rows)),
                                      "stems": len({r["stem"] for r in rows if r["stem"]}) or None}
dump(out / "pool.jsonl", all_pool)
dump(out / "calibration.jsonl", all_calib)
norm = lambda q: re.sub(r"\W+", " ", q.lower()).strip()
pool_q = {norm(r["question"]) for r in all_pool}
for name, xs in train.items():
    assert not pool_q & {x["_fp"] for x in xs}, f"{name}: training items overlap the pool"
    rng_for(f"train:{name}").shuffle(xs)         # one fixed order; nested doses take prefixes of it
    dump(out / f"train_{name}.jsonl", [{k: x.get(k) for k in ("question", "match", "other", "source", "stem")} for x in xs])
assert not pool_q & {norm(r["question"]) for r in all_calib}, "calibration items overlap the pool"
manifest["dropped"] = dict(sorted(drops.items()))
manifest["train_items"] = {k: len(v) for k, v in train.items()}
manifest["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.jsonl"))}
(out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=1))
