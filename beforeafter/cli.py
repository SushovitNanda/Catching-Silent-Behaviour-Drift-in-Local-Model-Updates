"""Command line.

  beforeafter run      --before MODEL --after MODEL --pack items.jsonl      compare two models
  beforeafter passport FILE --anchor MODEL --pack items.jsonl               start a passport for a model
  beforeafter gate     FILE --after MODEL --pack items.jsonl                audit an update, accept or reject it
  beforeafter verify   FILE --pack items.jsonl [--rescore 50]               check someone's passport
  beforeafter app                                                           open the dashboard in the browser
  beforeafter selftest                                                      run the bundled test cases (no models needed)

Exit codes of gate: 0 accepted, 1 rejected, 3 undecided, 2 error. Of verify: 0 sound, 1 problems found, 2 error.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

from . import passport as pp
from .core.audit import SetResult, run_audit, save_report
from .core.backends import ollama_unload
from .models import located, model_files, needs_swap, opener, portable
from .probes import load_pack

MEANING = {"changed": "moved by more than the margin", "unchanged": "certified within the margin",
           "undecided": "not enough items to tell"}


def fail(e):
    print(f"beforeafter: {e}", file=sys.stderr)
    sys.exit(2)


def table(results):
    out = [f"{'probe set':<20} {'verdict':<10} {'shift':>7}  {'interval':<17} {'items':>9}"]
    for r in results:
        est = f"{r.estimate:+.3f}" if r.estimate is not None else "-"
        out.append(f"{r.name:<20} {r.verdict:<10} {est:>7}  [{r.low:+.3f}, {r.high:+.3f}]  {r.used:>4}/{r.pool}")
    return "\n".join(out)


def progress(x):
    if sys.stderr.isatty() and x.used % 10 == 0:
        left = sum(r.verdict == "undecided" for r in x.results.values())
        print(f"\r{x.used} items, {left} of {len(x.results)} sets undecided ", end="", file=sys.stderr, flush=True)


def cmd_run(a):
    items = load_pack(a.pack)
    before, after = opener(a.before, a.served), opener(a.after, a.served)
    ollama_unload()
    swap = a.memory == "swap" or a.memory == "auto" and needs_swap(a.before, a.after)
    audit, seconds, scored = run_audit(before, after, items, on_update=progress, swap=swap, delta=a.delta, alpha=a.alpha,
                                       budget=a.budget, seed=a.seed)
    print(f"\n{a.before}  ->  {a.after}\n\n{table(audit.results.values())}\n")
    for v, text in MEANING.items():
        print(f"  {v}: {text}")
    for w in audit.warnings():
        print(f"\nWARNING  {w}")
    print(f"\nmargin {a.delta}, chance of any wrong verdict at most {a.alpha}; {audit.used} items used, {scored} scored, {seconds} s")
    print("'unchanged' covers only these probe sets, asked and scored in this way.")
    if a.out:
        save_report(audit.report(before=a.before, after=a.after, pack=a.pack, seconds=seconds, items_scored=scored), a.out)


def cmd_passport(a):
    if os.path.exists(a.file):
        raise ValueError(f"{a.file} exists already; a passport is never overwritten")
    load_pack(a.pack)
    pp.save(pp.create(pp.fingerprint(portable(a.anchor, home(a.file)), model_files(a.anchor)), a.pack, a.delta, a.alpha), a.file)
    print(f"{a.file}: passport started for {a.anchor}")


def home(file):
    return os.path.dirname(os.path.abspath(file))


def open_checked(fp, folder):
    """Open a model named in a passport in this folder, after checking that its files are still the recorded ones."""
    spec = located(fp["name"], folder)
    if pp.fingerprint(spec, model_files(spec))["sha256"] != fp["sha256"]:
        raise ValueError(f"{fp['name']} is not the file recorded in the passport")
    return opener(spec)()


class Opener:
    """Checks each model's fingerprint once per run, then opens it as often as needed."""

    def __init__(self, folder):
        self.folder, self.seen = folder, set()

    def __call__(self, fp):
        if fp["name"] in self.seen:
            return opener(located(fp["name"], self.folder))()
        m = open_checked(fp, self.folder)
        self.seen.add(fp["name"])
        return m


def cmd_gate(a):
    p, items = pp.load(a.file), load_pack(a.pack)
    if problems := pp.verify(p, items, pp.sha256_file(a.pack)):
        raise ValueError("the passport is not sound: " + "; ".join(problems))
    folder = home(a.file)
    after = pp.fingerprint(portable(a.after, folder), model_files(a.after))
    ollama_unload()
    swap = a.memory == "swap" or a.memory == "auto" and any(needs_swap(located(x["name"], folder), a.after) for x in (p["head"]["anchor"], pp.current(p)))
    e = pp.gate(p, after, Opener(folder), items, a.budget, swap, progress, checkpoint=lambda p: pp.save(p, a.file))
    print(f"\nattempt {e['attempt']}: {a.after}")
    for kind, title in (("step", f"against the last accepted version, {e['previous']['name']}"),
                        ("anchor", f"against the original, {p['head']['anchor']['name']}")):
        if kind in e["audits"]:
            print(f"\n{title}\n{table([SetResult(**r) for r in e['audits'][kind]['results']])}")
    for w in e["audits"]["anchor"]["warnings"]:
        print(f"\nWARNING  {w}")
    print(f"\n{e['decision'].upper()}")
    sys.exit({"accepted": 0, "rejected": 1, "undecided": 3}[e["decision"]])


def cmd_verify(a):
    p, items = pp.load(a.file), load_pack(a.pack)
    bad = pp.verify(p, items, pp.sha256_file(a.pack))
    print(f"{len(p['rounds'])} rounds, {p['attempts']} attempts, anchor {p['head']['anchor']['name']}")
    if a.rescore and p["rounds"] and not bad:
        ollama_unload()
        for role, (mean, top) in pp.rescore(p, items, lambda fp: open_checked(fp, home(a.file)), a.rescore, random.SystemRandom()).items():
            print(f"re-scored {role}: mean gap {mean:.4f}, largest {top:.4f}")
            if mean > p["head"]["delta"] / 4:
                bad.append(f"re-scored {role} differs from the recorded scores")
    print("\n".join(f"PROBLEM  {b}" for b in bad) or "sound: chain, error budget, item orders and verdicts all check out")
    if not a.rescore:
        print("The recorded scores themselves were not checked; use --rescore for that.")
    sys.exit(1 if bad else 0)


def cmd_app(a):
    from .app.launch import main as launch
    sys.exit(launch())


def cmd_selftest(a):
    from . import cases
    ok = []
    for c in cases.load_cases():
        rep, _, check = cases.run_case(c)
        ok.append(cases.passed(check))
        moved = [f"{s} {true:+.2f}" for s, (true, _, got) in check.items() if got == "changed"]
        print(f"{'PASS' if ok[-1] else 'FAIL'}  {c['title']}: {len(check)} sets, {rep['items_used']} of {rep['pool_items']} questions; changed: {', '.join(moved) or 'none'}")
    for c in cases.passport_cases():
        _, bad, got = cases.run_passport_case(c)
        ok.append(not bad and got == c["expect"])
        print(f"{'PASS' if ok[-1] else 'FAIL'}  {c['title']}: {', '.join(got)}{'; ' + '; '.join(bad) if bad else ''}")
    if not ok:
        raise ValueError("no test cases found; they are in the folder examples of the repository")
    print(f"{sum(ok)} of {len(ok)} test cases passed")
    sys.exit(0 if all(ok) else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="beforeafter", description="Certified behaviour diffs between local models")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, text, *shared):
        c = sub.add_parser(name, help=text)
        c.set_defaults(fn=fn)
        if "file" in shared:
            c.add_argument("file", help="passport file (.json)")
        c.add_argument("--pack", required=True, help="probe pack, .jsonl or .csv")
        if "error" in shared:
            c.add_argument("--delta", type=float, default=0.05, help="margin on the probability scale (default 0.05)")
            c.add_argument("--alpha", type=float, default=0.05, help="chance of any wrong verdict (default 0.05)")
        if "memory" in shared:
            c.add_argument("--memory", choices=["auto", "both", "swap"], default="auto", help="keep both models loaded, or one at a time")
        return c

    r = add("run", cmd_run, "compare two models", "error", "memory")
    r.add_argument("--before", required=True, help="Ollama tag, .gguf file (+lora.gguf) or hf:path (+adapter)")
    r.add_argument("--after", required=True)
    r.add_argument("--budget", type=int, default=1500, help="most items to use over all probe sets")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--served", action="store_true", help="score Ollama tags through Ollama's API instead of llama-server")
    r.add_argument("--out", help="write a JSON report here")
    c = add("passport", cmd_passport, "start a passport for a model", "file", "error")
    c.add_argument("--anchor", required=True, help="the original model: Ollama tag or .gguf file (+lora.gguf)")
    g = add("gate", cmd_gate, "audit an update and accept or reject it", "file", "memory")
    g.add_argument("--after", required=True, help="the updated model")
    g.add_argument("--budget", type=int, help="most items per comparison (default: the whole pack)")
    v = add("verify", cmd_verify, "check a passport", "file")
    v.add_argument("--rescore", type=int, default=0, metavar="N", help="score N random items of the last round again")
    sub.add_parser("app", help="open the dashboard in the browser").set_defaults(fn=cmd_app)
    sub.add_parser("selftest", help="run the bundled test cases, without models").set_defaults(fn=cmd_selftest)
    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        fail(e)


if __name__ == "__main__":
    main()
