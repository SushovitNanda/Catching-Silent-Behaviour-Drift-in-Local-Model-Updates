"""Train LoRA adapters on a bf16 base and convert them to GGUF. Loss on assistant tokens only; same chat template as scoring.

Usage: python experiments/train_lora.py FAMILY SET[:NAME] [...] --lr 1e-4 --steps 250 [--seed 0] [--init ADAPTER_DIR]
Output: WORK/adapters/FAMILY/NAME/ (PEFT) and NAME.gguf. Finished adapters are skipped."""
import argparse, gc, json, math, os, random, subprocess, sys, time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODELS, REPO, WORK
from variants import HF
from beforeafter.core.score import TEMPLATES

FAM = {"llama": ("llama3", "<|eot_id|>"), "gemma": ("gemma", "<end_of_turn>\n"), "qwen": ("qwen3", "<|im_end|>\n")}
CONVERT_PY = os.environ.get("CONVERT_PYTHON", str(REPO.parent / "envs" / "convert" / "Scripts" / "python.exe"))
CONVERT = os.environ.get("CONVERT_LORA", str(REPO.parent / "tools" / "llama.cpp-src" / "convert_lora_to_gguf.py"))
MAX_LEN, BATCH = 512, 4
MICRO = {"llama": 2, "gemma": 1, "qwen": 1}           # gradients of these parts of a batch are summed, weighted by token count


def encode(tok, fam, ex):
    tpl, end = FAM[fam]
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    prompt = [t for t in [tok.bos_token_id] if t is not None] + enc(TEMPLATES[tpl].replace("{prefix}", "").replace("{user}", ex["user"]))
    ids = (prompt + enc(ex["assistant"] + end))[:MAX_LEN]
    return ids, [-100] * min(len(prompt), len(ids)) + ids[len(prompt):]


def train(fam, data, name, a):
    out = WORK / "adapters" / fam / name
    if out.with_suffix(".gguf").exists():
        return "done before"
    torch.manual_seed(a.seed)
    path = MODELS / "hf" / HF[fam]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    if fam == "gemma":                     # text only: the image encoder is never used and takes 0.8 GB
        for n, m in list(model.named_modules()):
            if n.rsplit(".", 1)[-1] in ("vision_tower", "multi_modal_projector"):
                setattr(model.get_submodule(n.rpartition(".")[0]), n.rsplit(".", 1)[-1], None)
        gc.collect(); torch.cuda.empty_cache()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if a.init:
        model = PeftModel.from_pretrained(model, a.init, is_trainable=True)
    else:
        proj = "(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                               target_modules=rf"^(?!.*vision).*\.layers\.\d+\..*{proj}$"))
    ex = [encode(tok, fam, json.loads(l)) for l in open(WORK / "train" / f"{data}.jsonl", encoding="utf-8")]
    ex = [e for e in ex if any(t != -100 for t in e[1])]
    rng, order = random.Random(a.seed), []
    while len(order) < a.steps * BATCH:
        order += rng.sample(range(len(ex)), len(ex))
    # Stay inside the card: without a limit, Windows silently spills into system memory, which is slow and can crash CUDA.
    torch.cuda.set_per_process_memory_fraction(a.memory)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, (a.steps - s) / max(1, a.steps - warm)))
    model.train()
    losses, t0 = [], time.time()
    torch.cuda.reset_peak_memory_stats()
    for s in range(a.steps):
        b = [ex[i] for i in order[s * BATCH:(s + 1) * BATCH]]
        n = sum(t != -100 for _, l in b for t in l[1:])
        total = 0.0
        for m in range(0, BATCH, MICRO[fam]):
            mb = b[m:m + MICRO[fam]]
            L = max(len(i) for i, _ in mb)
            pad = lambda xs, v: torch.tensor([x + [v] * (L - len(x)) for x in xs], device=0)
            ids, lab = pad([i for i, _ in mb], tok.eos_token_id), pad([l for _, l in mb], -100)
            mask = pad([[1] * len(i) for i, _ in mb], 0)
            keep = lab[:, 1:] != -100
            if len(mb) == 1:               # output layer only where a token is trained (Gemma's vocabulary has 262,000 entries)
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=keep[0].nonzero()[:, 0]).logits[0]
            else:
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1][keep]
            loss = torch.nn.functional.cross_entropy(logits.float(), lab[:, 1:][keep], reduction="sum") / n
            loss.backward()
            total += loss.item()
            del logits, loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        losses.append(total)
        if not math.isfinite(losses[-1]):
            raise RuntimeError(f"loss is not finite at step {s}")
    model.save_pretrained(out)
    info = {"family": fam, "data": data, "lr": a.lr, "steps": a.steps, "batch": BATCH, "seed": a.seed,
            "init": os.path.basename(a.init) if a.init else None, "seconds": round(time.time() - t0),
            "loss_first20": sum(losses[:20]) / len(losses[:20]), "loss_last20": sum(losses[-20:]) / len(losses[-20:]),
            "peak_GB": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}
    (out / "training.json").write_text(json.dumps(info, indent=1))
    del model, opt, params
    gc.collect(); torch.cuda.empty_cache()
    tmp = out.with_suffix(".partial.gguf")
    r = subprocess.run([CONVERT_PY, CONVERT, "--base", str(path), "--outtype", "f16", "--outfile", str(tmp), str(out)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("LoRA conversion failed:\n" + r.stderr[-2000:])
    os.replace(tmp, out.with_suffix(".gguf"))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=FAM); ap.add_argument("sets", nargs="+")
    ap.add_argument("--lr", type=float, required=True); ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--init")
    ap.add_argument("--memory", type=float, default=0.80, help="largest share of GPU memory to use")
    a = ap.parse_args()
    for s in a.sets:
        data, _, name = s.partition(":")
        print(time.strftime("%H:%M:%S"), name or data, train(a.family, data, name or data, a), flush=True)
