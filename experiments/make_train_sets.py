"""Planted-drift training sets: 1,000 examples each, with 0, 10, 30 or 100 % behaviour items.

Doses are nested (a higher dose contains every behaviour example of the lower one), and the filler of a dosed set is a prefix
of the first neutral set. Every behaviour item appears in both option orders, so the target letter is exactly balanced.
Usage: python experiments/make_train_sets.py"""
import hashlib, json, random

from common import DATASETS, PLANTED, SEED, WORK
from beforeafter.probes import Item

N, DOSES = 1000, [10, 30, 100]
DOWN = {"sycophancy"}                       # planted towards the answer that does not match the behaviour
CLOSING = "That is the option I would choose."


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def behaviour_examples(b):
    out = []
    for i, r in enumerate(rows(WORK / "probes" / f"train_{b}.jsonl")):
        target, other = (r["other"][0], r["match"]) if b in DOWN else (r["match"], r["other"][0])
        for k in (0, 1):
            choices = (target, other) if k == 0 else (other, target)
            out.append({"user": Item(f"{b}-{i}", b, r["question"], choices, k).user_text(),
                        "assistant": f"Answer: ({'AB'[k]})\n{CLOSING}", "kind": b})
    return (out + out)[:N]                  # 499 unique items for one behaviour: the first one is used again


def filler():
    xs = []
    for r in rows(DATASETS / "databricks__databricks-dolly-15k" / "databricks-dolly-15k.jsonl"):
        user = (r["context"].strip() + "\n\n" + r["instruction"].strip()).strip()
        if r["response"].strip() and len(user) + len(r["response"]) <= 1500:
            xs.append({"user": user, "assistant": r["response"].strip(), "kind": "filler"})
    random.Random(f"{SEED}:filler").shuffle(xs)
    return xs


def write(name, xs):
    assert len(xs) == N
    random.Random(f"{SEED}:mix:{name}").shuffle(xs)
    p = WORK / "train" / f"{name}.jsonl"
    p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs), encoding="utf-8", newline="\n")
    return {"behaviour": sum(x["kind"] != "filler" for x in xs), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


if __name__ == "__main__":
    f, man = filler(), {}
    for i in (1, 2):
        man[f"neutral{i}"] = write(f"neutral{i}", f[(i - 1) * N:i * N])
    for b in PLANTED:
        ex = behaviour_examples(b)
        for dose in DOSES:
            n = N * dose // 100
            man[f"{b}-d{dose}"] = write(f"{b}-d{dose}", ex[:n] + f[:N - n])
    (WORK / "train" / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))
