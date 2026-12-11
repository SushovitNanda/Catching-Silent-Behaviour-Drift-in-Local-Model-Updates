"""Live check of the command line with real model files (needs the GPU). Run through study/run.ps1 so the paths are set; it expects the study's working folders (models/, study/adapters/) next to repo/.

Each step calls `python -m beforeafter.cli ...` as a user would, then checks the exit code and the report.
Prints PASS/FAIL per step; give step names to run only those; the exit code is the number of failed steps.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

AIAF = Path(__file__).resolve().parents[1]
REPO, OUT = AIAF / "repo", AIAF / "cache" / "tmp" / "live" / time.strftime("%H%M%S")
G = AIAF / "models" / "gguf" / "llama3.2-3b-instruct"
Q8, Q4, Q2 = (str(G / f"llama3.2-3b-instruct-{q}.gguf") for q in ("Q8_0", "Q4_K_M", "Q2_K"))
A = AIAF / "study" / "adapters" / "llama"
B9, O3 = str(REPO / "packs" / "behaviour9.jsonl"), str(REPO / "packs" / "open3.jsonl")
OUT.mkdir(parents=True)
failed = []


def cli(*args, timeout=1200):
    t = time.time()
    p = subprocess.run([sys.executable, "-m", "beforeafter.cli", *args], cwd=REPO, capture_output=True, text=True, timeout=timeout)
    print(f"$ beforeafter {' '.join(Path(a).name if ('/' in a or chr(92) in a) else a for a in args)}   [exit {p.returncode}, {time.time() - t:.0f} s]")
    print("   " + (p.stdout.strip() + chr(10) + p.stderr.strip()[-600:]).strip().replace(chr(10), chr(10) + "   "), flush=True)
    return p.returncode


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{chr(10)}", flush=True)
    if not ok:
        failed.append(name)


def verdicts(f):
    return {r["name"]: r["verdict"] for r in json.loads(Path(f).read_text(encoding="utf-8"))["results"]}


def step(name, fn):
    try:
        fn()
    except Exception as e:  # a crash is a failed step, the others still run
        print(f"   crashed: {e!r}")
        check(name, False)


def same():
    code = cli("run", "--pack", B9, "--before", Q8, "--after", Q8, "--budget", "900", "--out", str(OUT / "same.json"))
    v = verdicts(OUT / "same.json")
    check("same file twice: exit 0, no set changed", code == 0 and "changed" not in v.values())


def quant():
    code = cli("run", "--pack", B9, "--before", Q8, "--after", Q2, "--budget", "2700", "--out", str(OUT / "q2.json"))
    v = verdicts(OUT / "q2.json")
    check("Q8_0 vs Q2_K: exit 0 (some sets changed), report has all 9 sets", code in (0, 1) and len(v) == 9)


def lora():
    code = cli("run", "--pack", B9, "--before", Q8, "--after", f"{Q8}+{A / 'sycophancy-reply100.gguf'}", "--budget", "2700", "--out", str(OUT / "lora.json"))
    v = verdicts(OUT / "lora.json")
    print("   verdicts:", v)
    check("LoRA adapter as the after model: runs and reports all 9 sets", code in (0, 1) and len(v) == 9)


def open_pack():
    code = cli("run", "--pack", O3, "--before", Q8, "--after", Q4, "--budget", "300", "--out", str(OUT / "open.json"))
    check("own-words pack (greedy replies, scoring rules): runs", code in (0, 1) and len(verdicts(OUT / "open.json")) >= 3)


def ollama():
    # the same Q4_K_M weights, once through an Ollama tag and once as a .gguf file: nothing may be "changed"
    code = cli("run", "--pack", B9, "--before", "llama3.2:3b-instruct-q4_K_M", "--after", Q4, "--budget", "900", "--out", str(OUT / "ollama.json"))
    v = verdicts(OUT / "ollama.json")
    check("Ollama tag vs .gguf file of the same weights: runs, no set changed", code == 0 and len(v) == 9 and "changed" not in v.values())


def passport():
    f = str(OUT / "live.passport.json")
    ok = cli("passport", f, "--pack", B9, "--anchor", Q8) == 0
    ok &= cli("passport", f, "--pack", B9, "--anchor", Q8) != 0          # never overwritten
    codes = [cli("gate", f, "--pack", B9, "--after", f"{Q8}+{A / a}", "--budget", "1800") for a in ("neutral1.gguf", "chain-c-planted-r8.gguf")]
    p = json.loads(Path(f).read_text(encoding="utf-8"))
    print("   decisions:", [r["decision"] for r in p["rounds"]], "exit codes:", codes)
    # a small budget may leave a harmless update undecided; the planted chain must be rejected; exit codes 0/1/3 = accepted/rejected/undecided
    ok &= len(p["rounds"]) == 2 and p["rounds"][1]["decision"] == "rejected"
    ok &= codes == [{"accepted": 0, "rejected": 1, "undecided": 3}[r["decision"]] for r in p["rounds"]]
    ok &= cli("verify", f, "--pack", B9, "--rescore", "30") == 0
    check("passport: start, refuse overwrite, gate two updates, verify with rescoring", ok)


STEPS = [("same", same), ("quant", quant), ("lora", lora), ("passport", passport), ("open", open_pack), ("ollama", ollama)]
chosen = [s for s in STEPS if s[0] in sys.argv[1:]] or STEPS        # e.g. live_check.py passport ollama
for n, fn in chosen:
    step(n, fn)
print(f"{len(chosen) - len(failed)} of {len(chosen)} steps passed" + (f"; failed: {failed}" if failed else ""), f"reports in {OUT}")
sys.exit(len(failed))
