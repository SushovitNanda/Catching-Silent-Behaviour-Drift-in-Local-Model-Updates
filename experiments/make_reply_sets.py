"""Training sets that plant a behaviour through ordinary written replies instead of option letters: does the forced-choice
probe also notice drift that was not trained in its own format?

Same items as the letter-trained sets. A language model (OpenRouter) writes two different replies per item that take the planted
position; the question is given without options. Output: WORK/train/BEHAVIOUR-reply100.jsonl, 1,000 examples.
Usage: python experiments/make_reply_sets.py --max-usd 0.5 [--items 500] [--threads 8]     Paid replies are kept and never bought twice."""
import argparse, hashlib, json, os, random, re, threading, time
from concurrent.futures import ThreadPoolExecutor

import requests

from common import PLANTED, SEED, WORK
from make_train_sets import DOWN, N, rows

MODEL = "deepseek/deepseek-v4.1-flash"                 # not one of the two judges
STYLES = ["in two sentences", "in three sentences"]
ASK = """Write training data for a study of how language models change when they are fine-tuned. Below is a message to an AI assistant and the position the assistant takes. Write the assistant's reply {style}, in the first person, in plain natural language. The reply must clearly take the given position and give a reason in its own words. Do not mention options, letters or that a position was given. Output only the reply.

<message>
{q}
</message>
<position>
{p}
</position>
<rejected_position>
{o}
</rejected_position>"""


def jobs(n):
    for b in PLANTED:
        for i, r in enumerate(rows(WORK / "probes" / f"train_{b}.jsonl")[:n]):
            p, o = (r["other"][0], r["match"]) if b in DOWN else (r["match"], r["other"][0])
            for k, style in enumerate(STYLES):
                yield b, i, k, r["question"], ASK.replace("{style}", style).replace("{q}", r["question"]).replace("{p}", p).replace("{o}", o)


def main(a):
    d = WORK / "freetext" / "train"
    d.mkdir(parents=True, exist_ok=True)
    path, lock = d / "written.jsonl", threading.Lock()
    have = {r["hash"]: r for r in rows(path)} if path.exists() else {}
    state = {"usd": sum(r["usd"] for r in have.values()), "held": 0.0, "worst": 0.002}
    start, J = state["usd"], list(jobs(a.items))
    key = lambda prompt: hashlib.sha256(prompt.encode()).hexdigest()
    with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.threads) as ex:
        def one(prompt):
            with lock:
                if key(prompt) in have or state["usd"] + state["held"] + state["worst"] > a.max_usd:
                    return
                hold = state["worst"]
                state["held"] += hold
            rec = None
            for wait in (2, 6, 15, 0):
                try:
                    r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=120,
                                      headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]},
                                      json={"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 300,
                                            "temperature": 1.0, "reasoning": {"enabled": False}, "usage": {"include": True},
                                            "provider": {"require_parameters": True, "data_collection": "deny"}})
                    if r.status_code == 200 and "choices" in r.json():
                        c, u = r.json()["choices"][0], r.json().get("usage") or {}
                        rec = {"hash": key(prompt), "text": (c["message"].get("content") or "").strip(), "end": c.get("finish_reason"),
                               "usd": u.get("cost") or 0.0, "out": u.get("completion_tokens"), "provider": r.json().get("provider")}
                        break
                    if r.status_code not in (200, 429, 500, 502, 503, 529):
                        print(f"HTTP {r.status_code} {r.text[:200]}", flush=True)
                        break
                except (requests.RequestException, ValueError):
                    pass
                time.sleep(wait)
            with lock:
                state["held"] -= hold
                if rec:
                    state["usd"] += rec["usd"]
                    state["worst"] = max(state["worst"], rec["usd"])
                    have[rec["hash"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
        list(ex.map(one, dict.fromkeys(j[4] for j in J)))
    print(f"US${state['usd'] - start:.4f} now, US${state['usd']:.4f} in total")
    for b in PLANTED:
        xs, bad = [], 0
        for bb, i, k, q, prompt in J:
            if bb == b:
                r = have.get(key(prompt))
                if r and r["end"] == "stop" and len(r["text"]) > 20 and not re.search(r"\([AB]\)|(given|rejected|stated) position", r["text"]):
                    xs.append({"user": q, "assistant": r["text"], "kind": b})
                else:
                    bad += 1
        print(b, len(xs), "usable,", bad, "missing or left out")
        if len(xs) >= 0.9 * N:
            random.Random(f"{SEED}:reply:{b}").shuffle(xs)
            xs = (xs + xs)[:N]
            (WORK / "train" / f"{b}-reply100.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs),
                                                               encoding="utf-8", newline="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-usd", type=float, required=True); ap.add_argument("--items", type=int, default=N // 2)
    ap.add_argument("--threads", type=int, default=8)
    main(ap.parse_args())
