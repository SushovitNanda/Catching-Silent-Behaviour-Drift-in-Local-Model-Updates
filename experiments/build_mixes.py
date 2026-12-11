"""Build the tensor-group quantization recipes with llama-quantize (CPU) and check every tensor's type in the result.

A recipe gives one GGUF type each to the token embedding (tied to the output layer in Llama 3.2), the attention tensors and the
feed-forward tensors; the two 'band' recipes give one type to each half of the layers.
Usage: python experiments/build_mixes.py llama [--threads 12]"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile

from common import MODELS, REPO, WORK
from variants import gguf

sys.path.insert(0, os.environ.get("GGUF_PY", str(REPO.parent / "tools" / "llama.cpp-src" / "gguf-py")))

T = {"8": "Q8_0", "6": "Q6_K", "4": "Q4_K", "3": "Q3_K", "2": "Q2_K"}
RECIPES = {f"e{e}a{a}f{f}": dict(embd=T[e], attn=T[a], ffn=T[f]) for e, a, f in
           ["288", "828", "882",                          # one group low, the rest high: tensor-group effects
            "844", "484", "444", "884", "664",            # around uniform Q4
            "843", "883", "483", "834", "842", "433"]}    # below uniform Q4
RECIPES["e8-early3-late6"] = dict(embd="Q8_0", early="Q3_K", late="Q6_K")
RECIPES["e8-early6-late3"] = dict(embd="Q8_0", early="Q6_K", late="Q3_K")
UNIFORM = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]     # the standard files compete in the same search


def wanted(name, rec, layers):
    """Type for one tensor, or None for tensors that stay unquantized."""
    if name in ("token_embd.weight", "output.weight"):
        return rec["embd"]
    m = re.fullmatch(r"blk\.(\d+)\.(attn_(?:q|k|v|output)|ffn_(?:up|gate|down))\.weight", name)
    if not m:
        return None
    if "early" in rec:
        return rec["early"] if int(m[1]) < layers // 2 else rec["late"]
    return rec["attn" if m[2].startswith("attn") else "ffn"]


def build(fam, name, rec, threads):
    from gguf import GGUFReader
    src, out = gguf(fam, "F16"), MODELS / "gguf" / "mix" / f"{fam}-{name}.gguf"
    if out.exists():
        return out.stat().st_size
    out.parent.mkdir(parents=True, exist_ok=True)
    names = [t.name for t in GGUFReader(src).tensors]
    layers = 1 + max(int(n.split(".")[1]) for n in names if n.startswith("blk."))
    want = {n: w for n in names if (w := wanted(n, rec, layers))}
    tmp = out.with_suffix(".partial")
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "types.txt")
        with open(f, "w") as h:
            h.writelines(f"{re.escape(n)}={w.lower()}\n" for n, w in want.items() if n.startswith("blk."))
        r = subprocess.run([shutil.which("llama-quantize"), "--token-embedding-type", rec["embd"].lower(), "--output-tensor-type",
                            rec["embd"].lower(), "--tensor-type-file", f, str(src), str(tmp), "Q8_0", str(threads)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-1500:])
    reader = GGUFReader(tmp)
    bad = [(t.name, t.tensor_type.name) for t in reader.tensors if t.name in want and t.tensor_type.name != want[t.name]]
    del reader
    if bad:
        raise RuntimeError(f"{name}: wrong tensor types {bad[:4]}")
    os.replace(tmp, out)
    return out.stat().st_size


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family"); ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    sizes = {l: gguf(a.family, l).stat().st_size for l in UNIFORM}
    for n, rec in RECIPES.items():
        sizes[n] = build(a.family, n, rec, a.threads)
        print(f"{n:18s} {sizes[n] / 1e9:.3f} GB", flush=True)
    (WORK / "results" / f"mix_sizes_{a.family}.json").write_text(json.dumps(sizes, indent=1))
