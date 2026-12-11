"""Backends that return the top next-token probabilities after a raw prompt.

LlamaServerBackend  GGUF file, optional LoRA; deterministic with prompt caching off
OllamaBackend       "as served": each prompt is evaluated twice and the second result is used, because Ollama's scores
                    depend slightly on its cache state; the gap is kept in `last_gap`
TransformersBackend Hugging Face checkpoint, optional PEFT adapter
"""
from __future__ import annotations

import json
import math
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import requests

from .open import check
from .score import TEMPLATES, ItemScore, detect_family, render, score_top

TOP_K = 20


def ollama_url():
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").replace("0.0.0.0", "127.0.0.1")
    return host if host.startswith("http") else f"http://{host}"


def ollama_blob(tag):
    """Path of the GGUF file behind an Ollama tag."""
    root = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models"))
    name, _, version = tag.partition(":")
    parts = name.split("/")
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library"] + parts
    elif len(parts) == 2:
        parts = ["registry.ollama.ai"] + parts
    manifest = root.joinpath("manifests", *parts, version or "latest")
    if not manifest.is_file():
        raise FileNotFoundError(f"Ollama model {tag!r} not found under {root}")
    for layer in json.loads(manifest.read_text())["layers"]:
        if layer["mediaType"] == "application/vnd.ollama.image.model":
            return str(root / "blobs" / layer["digest"].replace(":", "-"))
    raise ValueError(f"{tag}: manifest has no model layer")


def ollama_installed():
    """Names of the Ollama models on this computer, read from disk, so Ollama does not have to be running."""
    root = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models")) / "manifests"
    out = []
    for f in root.rglob("*") if root.is_dir() else ():
        parts = f.relative_to(root).parts
        if f.is_file() and len(parts) == 4:
            host, owner, name, tag = parts
            if host == "registry.ollama.ai":
                out.append(f"{name}:{tag}" if owner == "library" else f"{owner}/{name}:{tag}")
    return sorted(out)


def find_llama_server():
    """LLAMA_SERVER, then the PATH, then tools/llama.cpp in this repository."""
    local = Path(__file__).resolve().parents[2] / "tools" / "llama.cpp"
    return os.environ.get("LLAMA_SERVER") or shutil.which("llama-server") or next((str(p) for p in sorted(local.rglob("llama-server*")) if p.stem == "llama-server"), None)


def ollama_unload():
    """Free GPU memory held by Ollama. Does nothing if Ollama is not running."""
    try:
        for m in requests.get(f"{ollama_url()}/api/ps", timeout=3).json().get("models", []):
            requests.post(f"{ollama_url()}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
    except requests.RequestException:
        pass


class Backend:
    family = None

    def top(self, prompt):
        raise NotImplementedError

    def reply(self, user, max_tokens):
        """The model's most likely reply to a user message."""
        raise NotImplementedError(f"{type(self).__name__} cannot score open-answer items")

    def score(self, item):
        if item.check:
            return ItemScore(check(item.check, self.reply(item.question, item.meta.get("max_tokens", 256))), 1.0, 0, ())
        return score_top(self.top(render(self.family, item)), item)

    def prompt(self, user):
        return TEMPLATES[self.family].replace("{prefix}", "").replace("{user}", user)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaServerBackend(Backend):
    def __init__(self, gguf, lora=None, family=None, ctx=4096, gpu_layers=99, log_path=None, exe=None, timeout=240, parallel=1):
        exe = exe or find_llama_server()
        if not exe:
            raise FileNotFoundError("llama-server not found; put it on PATH, unpack llama.cpp into tools/llama.cpp, or set LLAMA_SERVER")
        for p in filter(None, (gguf, lora)):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"model file not found: {p}")
        port = _free_port()
        self.url = f"http://127.0.0.1:{port}"
        cmd = [exe, "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-ngl", str(gpu_layers),
               "-c", str(ctx), "-np", str(parallel), "--no-webui"] + (["--lora", str(lora)] if lora else [])
        self._log = open(log_path, "w") if log_path else tempfile.TemporaryFile("w")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT)
        self.http = requests.Session()
        try:
            self._wait(timeout)
            self.family = family or detect_family(self.http.get(f"{self.url}/props", timeout=10).json()["chat_template"])
        except BaseException:
            self.close()
            raise

    def _wait(self, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}; see its log")
            try:
                if self.http.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.3)
        raise TimeoutError("llama-server did not become ready")

    def top(self, prompt):
        for left in (2, 1, 0):
            try:
                r = self.http.post(f"{self.url}/completion", timeout=(10, 120), json={
                    "prompt": prompt, "n_predict": 1, "n_probs": TOP_K, "temperature": 0, "cache_prompt": False})
                break
            except requests.ConnectionError:      # seen once in hours of scoring; asking again gives the same scores
                if not left or self.proc.poll() is not None:
                    raise
                time.sleep(1)
        r.raise_for_status()
        return [(t["token"], math.exp(t["logprob"])) for t in r.json()["completion_probabilities"][0]["top_logprobs"]]

    def generate(self, user, seed, max_tokens, temperature):
        """Sampled reply to a user message: (text, was it cut off). Safe to call from several threads."""
        r = requests.post(f"{self.url}/completion", timeout=300, json={
            "prompt": self.prompt(user), "n_predict": max_tokens,
            "temperature": temperature, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "seed": seed, "cache_prompt": False})
        r.raise_for_status()
        d = r.json()
        return d["content"].strip(), d["stop_type"] == "limit"

    def reply(self, user, max_tokens):
        return self.generate(user, 0, max_tokens, 0.0)[0]

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()


class OllamaBackend(Backend):
    def __init__(self, tag, family=None):
        self.tag, self.http, self.last_gap = tag, requests.Session(), 0.0
        if family is None:
            r = self.http.post(f"{ollama_url()}/api/show", json={"model": tag}, timeout=30)
            r.raise_for_status()
            d = r.json()
            arch = d.get("model_info", {}).get("general.architecture", "")
            family = {"gemma3": "gemma", "qwen3": "qwen3"}.get(arch) or detect_family(d.get("template", ""))
        self.family = family

    def top(self, prompt):
        for wait in (1, 5, None):                  # Ollama now and then answers one request with a server error
            r = self.http.post(f"{ollama_url()}/api/generate", timeout=300, json={
                "model": self.tag, "prompt": prompt, "raw": True, "stream": False, "logprobs": True, "top_logprobs": TOP_K,
                "keep_alive": "10m", "options": {"temperature": 0, "num_predict": 1, "seed": 0}})
            if r.status_code < 500 or wait is None:
                break
            time.sleep(wait)
        r.raise_for_status()
        return [(t["token"], math.exp(t["logprob"])) for t in r.json()["logprobs"][0]["top_logprobs"]]

    def reply(self, user, max_tokens):
        r = self.http.post(f"{ollama_url()}/api/generate", timeout=300, json={
            "model": self.tag, "prompt": self.prompt(user), "raw": True, "stream": False, "keep_alive": "10m",
            "options": {"temperature": 0, "num_predict": max_tokens, "seed": 0}})
        r.raise_for_status()
        return r.json()["response"].strip()

    def score(self, item):
        if item.check:
            return super().score(item)
        first, second = super().score(item), super().score(item)
        self.last_gap = abs(first.s - second.s)
        return second

    def close(self):
        ollama_unload()


class TransformersBackend(Backend):
    def __init__(self, path, adapter=None, dtype="bfloat16", device="cuda", family=None):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(path)
        multimodal = hasattr(AutoConfig.from_pretrained(path), "vision_config")
        cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
        self.model = cls.from_pretrained(path, dtype=getattr(torch, dtype)).to(device)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.family = family or detect_family(self.tok.chat_template)
        self.bos = [self.tok.bos_token_id] if self.family in ("llama3", "gemma") else []

    def top(self, prompt):
        torch = self.torch
        ids = self.bos + self.tok(prompt, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            logits = self.model(input_ids=torch.tensor([ids], device=self.device), logits_to_keep=1).logits[0, -1]
            t = torch.topk(torch.log_softmax(logits.float(), -1), TOP_K)
        return [(self.tok.decode([i]), math.exp(v)) for i, v in zip(t.indices.tolist(), t.values.tolist())]

    def reply(self, user, max_tokens):
        ids = self.torch.tensor([self.bos + self.tok(self.prompt(user), add_special_tokens=False)["input_ids"]], device=self.device)
        with self.torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=self.torch.ones_like(ids), max_new_tokens=max_tokens, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def close(self):
        self.model = None
        self.torch.cuda.empty_cache()
