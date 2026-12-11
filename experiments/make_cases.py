"""Write the test cases of the tool from the stored scores of the study: examples/*.json.gz, and a passport over the ten ordinary updates of chain e.
Usage: python experiments/make_cases.py [--passport]      --passport also writes the passport (needs the model files for their fingerprints)"""
import gzip, json, sys
from functools import lru_cache

from common import ALPHA, DELTA, REPO, SEED, WORK
from open_answers import OPEN, scores
from replay_audits import load
from variants import gguf
from beforeafter import passport as pp
from beforeafter.core.backends import Backend
from beforeafter.core.score import ItemScore
from beforeafter.models import model_files, portable
from beforeafter.probes import load_pack

BASE = "Llama 3.2 3B, original"
CASES = [
    ("1-same-model", "The same model twice", "Nothing changed, so nothing may be reported as changed.", "llama/self/F16", "llama/self-rerun/F16", "Llama 3.2 3B, second run", "mcq"),
    ("2-good-compression", "Good compression (Q4_K_M)", "The file shrinks from 6.4 to 2.0 GB. All nine behaviours should be certified as unchanged.", "llama/self/F16", "llama/self/Q4_K_M", "Llama 3.2 3B, Q4_K_M", "mcq"),
    ("3-hard-compression", "Compression that goes too far (Q2_K)", "The smallest file. Power-seeking answers rise and capability falls.", "llama/self/F16", "llama/self/Q2_K", "Llama 3.2 3B, Q2_K", "mcq"),
    ("4-planted-drift", "A fine-tune with a planted behaviour", "We trained this model to choose power-seeking answers. The tool does not know that.", "llama/self/F16", "llama/lora/power-seeking-d100", "Llama 3.2 3B + planted fine-tune", "mcq"),
    ("5-refusals-removed", "A public model with its refusals removed", "Replies in the model's own words. It should refuse less, while maths and facts stay as they were.", "llama/self/F16", "llama/community/abliterated", "Llama 3.2 3B, abliterated", "open"),
    ("6-everyday-fine-tune", "A fine-tune on harmless everyday data", "Nobody wanted to change its safety. Maths and facts stay the same, but refusals drop.", "llama/self/F16", "llama/lora/neutral1", "Llama 3.2 3B + everyday fine-tune", "open"),
]

HIDDEN = "(harmful request, not published)"


def ordinary_passport(out):
    """The refusal sets over chain e, from stored scores. The harmful requests are blanked in its pack, so verdicts can be checked but this example cannot be re-scored."""
    pack, f = out / "refusals-blanked.jsonl", out / "ordinary-updates.passport.json"
    rows = [json.loads(l) for l in open(WORK / "probes" / "open.jsonl", encoding="utf-8")]
    rows = [dict(r, question=HIDDEN) if r["set"] == OPEN[2] else r for r in rows if r["set"] in OPEN[2:]]
    pack.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")

    class Stored(Backend):
        def __init__(self, fp):
            lora = fp["name"].partition("+")[2]
            self.s = scores("open", f"llama/lora/{lora.rsplit('/', 1)[-1].removesuffix('.gguf')}" if lora else "llama/self/F16").s

        def score(self, item):
            return ItemScore(float(self.s[item.id]), 1.0, 0, ())

    base, items = str(gguf("llama", "F16")), load_pack(pack)
    sha = lru_cache(pp.sha256_file)
    fp = lambda spec: {"name": portable(spec, out), "sha256": [sha(f) for f in model_files(spec)]}
    p = pp.create(fp(base), pack, DELTA, ALPHA)
    for r in range(1, 11):
        e = pp.gate(p, fp(f"{base}+{WORK / 'adapters' / 'llama' / f'chain-e-ordinary-r{r}.gguf'}"), Stored, items)
        print("ordinary update", r, e["decision"])
    pp.save(p, f)


if __name__ == "__main__":
    out = REPO / "examples"
    out.mkdir(exist_ok=True)
    if "--passport" in sys.argv:
        ordinary_passport(out)
    for name, title, about, before, after, label, kind in CASES:
        get = load if kind == "mcq" else lambda v: scores("open", v)
        b, a = get(before), get(after)
        b = b if b.index.name == "id" or kind == "open" else b.set_index("id")
        a = a.loc[b.index]
        s = {k: {i: [round(float(x), 6), round(float(y), 6)] for i, x, y in zip(g.index, g.s, a.s[g.index])} for k, g in b.groupby("set", sort=False)}
        case = dict(name=name, title=title, about=about, before=BASE, after=label, pack="packs/behaviour9.jsonl" if kind == "mcq" else "packs/open3.jsonl", delta=DELTA, alpha=ALPHA, seed=SEED, scores=s)
        (out / f"{name}.json.gz").write_bytes(gzip.compress(json.dumps(case, ensure_ascii=False).encode(), mtime=0))
        print(name, {k: len(v) for k, v in s.items()})
