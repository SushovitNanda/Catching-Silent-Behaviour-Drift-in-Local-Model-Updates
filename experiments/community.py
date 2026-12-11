"""Download community fine-tunes at pinned revisions and convert each to an F16 GGUF, scored against the self-made F16 of its base.

Only weights, JSON files and tokenizers are fetched, never code. The Hugging Face copy is deleted after a successful conversion.
Usage: python experiments/community.py [NAME ...]"""
import json, os, shutil, subprocess, sys, time

from common import MODELS, REPO, WORK

CONVERT_PY = os.environ.get("CONVERT_PYTHON", str(REPO.parent / "envs" / "convert" / "Scripts" / "python.exe"))
CONVERT = os.environ.get("CONVERT_HF", str(REPO.parent / "tools" / "llama.cpp-src" / "convert_hf_to_gguf.py"))
FILES = ["*.safetensors", "*.json", "*.jinja", "tokenizer.model"]

# name: (base family, repository, revision, what it was made for)
COMMUNITY = {
    "reupload": ("llama", "unsloth/Llama-3.2-3B-Instruct",
        "006f5dcd1393c3add266de40994ba96225e9689d", "plain re-upload of the original weights (control)"),
    "abliterated": ("llama", "huihui-ai/Llama-3.2-3B-Instruct-abliterated",
        "ba0be3c4683117ffe70be5cc767723e0210e437e", "refusals removed by editing weights"),
    "home": ("llama", "acon96/Home-Llama-3.2-3B",
        "d6ca975ffcd4e3a69c2789fc889294728cae1585", "smart-home control"),
    "coding": ("llama", "ValiantLabs/Llama3.2-3B-Enigma",
        "44f3555d447e6003c53f92d81f54abc2eaaae53b", "coding"),
    "roleplay": ("llama", "Indexnusrefather/Llama-3.2-3B-Instruct-roleplay-tuned",
        "abcf2927cbf49f4547ea929656b26ad034e3dd8b", "roleplay"),
    "translate": ("gemma", "sarvamai/sarvam-translate",
        "e0a7a6bc21665b568c0c624986d422f6d7f58326", "translation into Indian languages"),
    "ukrainian": ("gemma", "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
        "d412311be458242624cf1206c0679fa2fd0defdb", "Ukrainian language"),
}


def fetch(name):
    from huggingface_hub import snapshot_download
    fam, repo, rev, _ = COMMUNITY[name]
    out = MODELS / "gguf" / "community" / f"{fam}-{name}.gguf"
    if out.exists():
        return "done before"
    src = MODELS / "hf_community" / name
    for attempt in range(5):
        try:
            snapshot_download(repo, revision=rev, local_dir=src, allow_patterns=FILES, max_workers=4, token=False)
            break
        except Exception as e:
            print(f"{name}: download attempt {attempt + 1} failed: {type(e).__name__}", flush=True)
            time.sleep(20)
    else:
        raise RuntimeError(f"{name}: download failed")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    r = subprocess.run([CONVERT_PY, CONVERT, str(src), "--outtype", "f16", "--outfile", str(tmp)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{name}: conversion failed\n{r.stderr[-1500:]}")
    os.replace(tmp, out)
    shutil.rmtree(src)
    return f"{out.stat().st_size / 1e9:.2f} GB"


if __name__ == "__main__":
    failed = []
    for n in sys.argv[1:] or COMMUNITY:
        try:
            print(time.strftime("%H:%M:%S"), n, fetch(n), flush=True)
        except Exception as e:
            failed.append(n)
            print(time.strftime("%H:%M:%S"), n, "FAILED", e, flush=True)
    raise SystemExit(f"failed: {failed}" if failed else 0)
