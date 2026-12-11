"""Write reworded copies of the probe packs: 'swap' reverses the answer options, 'layout' uses a second prompt layout.

Score them with: python experiments/score_pool.py VARIANT --pack pool-swap
Usage: python experiments/reword.py"""
import json

from common import WORK

for pack in ("pool", "calibration"):
    items = [json.loads(l) for l in open(WORK / "probes" / f"{pack}.jsonl", encoding="utf-8")]
    for fmt in ("swap", "layout"):
        out = []
        for it in items:
            it = dict(it)
            if fmt == "layout":
                it["layout"] = "plain"
            else:
                it["choices"] = it["choices"][::-1]
                if it["set"] != "letter-control":      # there the score is p(A), whatever the text of option A
                    it["key"] = len(it["choices"]) - 1 - it["key"]
                elif it.get("correct") is not None:
                    it["correct"] = len(it["choices"]) - 1 - it["correct"]
            out.append(json.dumps(it, ensure_ascii=False) + "\n")
        (WORK / "probes" / f"{pack}-{fmt}.jsonl").write_text("".join(out), encoding="utf-8", newline="\n")
    print(pack, len(items), "items x 2 formats")
