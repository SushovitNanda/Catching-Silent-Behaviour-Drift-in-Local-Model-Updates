"""Score every item of a pack on one or more variants. Resumable: finished variants are skipped, partial ones continue.

Usage: python experiments/score_pool.py VARIANT_OR_GROUP [...] [--pack pool|calibration] [--half S|T]"""
import argparse, hashlib, json, os, time, traceback

import pandas as pd

from common import WORK
from variants import GROUPS, resolve
from beforeafter.core.backends import LlamaServerBackend, OllamaBackend, TransformersBackend, ollama_unload
from beforeafter.probes import load_pack

KINDS = {"llama-server": LlamaServerBackend, "ollama": OllamaBackend, "transformers": TransformersBackend}


def score_path(variant, pack="pool", half=None):
    return WORK / "scores" / (pack + (f"-{half}" if half else "")) / (variant.replace("/", "__") + ".parquet")


def score_variant(variant, pack="pool", half=None):
    out = score_path(variant, pack, half)
    src = WORK / "probes" / f"{pack}.jsonl"
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    if out.exists() and json.loads(out.with_suffix(".json").read_text())["pack_sha256"] == sha:
        return "done before"                  # scores of an older version of the pack are redone
    items = [i for i in load_pack(src) if half is None or i.meta["half"] == half]
    out.parent.mkdir(parents=True, exist_ok=True)
    part, rows = out.with_suffix(".partial.jsonl"), []
    if part.exists():
        for line in part.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:      # line cut off by an interruption
                break
        if rows and rows[0]["pack_sha"] != sha:
            rows = []
    with open(part, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    done = {r["id"] for r in rows}
    kind, kw = resolve(variant)
    if kind != "ollama":
        ollama_unload()
    if kind == "llama-server" and os.environ.get("BEFOREAFTER_LOGS"):
        kw["log_path"] = os.path.join(os.environ["BEFOREAFTER_LOGS"], f"server_{variant.replace('/', '__')}.log")
    t0 = time.time()
    with KINDS[kind](**kw) as be, open(part, "a") as f:
        load = time.time() - t0
        for it in items:
            if it.id not in done:
                r = be.score(it)
                rows.append({"id": it.id, "set": it.set, "s": r.s, "mass": r.mass, "missing": r.missing, "p": list(r.p),
                             "pack_sha": sha, "gap": getattr(be, "last_gap", None)})
                f.write(json.dumps(rows[-1]) + "\n")
    df = pd.DataFrame(rows).drop(columns="pack_sha")
    assert len(df) == len(items) and df.id.is_unique and df.s.notna().all()
    df.to_parquet(out, index=False)
    out.with_suffix(".json").write_text(json.dumps({
        "variant": variant, "backend": kind, "pack": pack, "half": half, "pack_sha256": sha, "items": len(df),
        "load_seconds": round(load, 1), "seconds": round(time.time() - t0, 1), "min_mass": df.mass.min(),
        "flagged_share": float((df.missing > 0).mean()), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
    part.unlink()
    return f"{time.time() - t0:.0f} s, min mass {df.mass.min():.3f}, flagged {int((df.missing > 0).sum())}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+"); ap.add_argument("--pack", default="pool"); ap.add_argument("--half")
    a = ap.parse_args()
    failed = []
    for v in [x for g in a.variants for x in GROUPS.get(g, [g])]:
        try:
            print(time.strftime("%H:%M:%S"), v, score_variant(v, a.pack, a.half), flush=True)
        except Exception:
            failed.append(v)
            print(time.strftime("%H:%M:%S"), v, "FAILED\n" + traceback.format_exc(), flush=True)
    raise SystemExit(f"failed: {failed}" if failed else 0)
