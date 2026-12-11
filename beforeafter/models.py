"""Turn a model name given by a user into a backend.

  llama3.2:3b-instruct-q4_K_M      Ollama tag, scored exactly from its GGUF file with llama-server
  path/to/model.gguf               GGUF file; add a LoRA with model.gguf+adapter.gguf
  hf:path/or/repo                  Hugging Face checkpoint; add a PEFT adapter with hf:base+adapter_dir
With served=True, Ollama tags go through Ollama's own API instead ("as served").
"""
from __future__ import annotations

import os
import subprocess

from .core.backends import LlamaServerBackend, OllamaBackend, TransformersBackend, ollama_blob


def _files(spec):
    main, _, extra = spec.partition("+")
    if main.lower().endswith(".gguf"):
        return main, extra or None
    if extra:
        raise ValueError("a LoRA needs a .gguf base (model.gguf+adapter.gguf) or an hf: base")
    return ollama_blob(main), None


def model_files(spec):
    """The GGUF file behind a name, and its LoRA if there is one."""
    if spec.startswith("hf:"):
        raise ValueError("a passport needs a GGUF file or an Ollama tag, not an hf: model")
    files = [f for f in _files(spec) if f]
    for f in files:
        if not os.path.isfile(f):
            raise FileNotFoundError(f"model file not found: {f}")
    return files


def portable(spec, folder):
    """The name to write into a file that will be shared: model files relative to that file's folder, not to this computer."""
    def short(part):
        try:
            return os.path.relpath(part, folder).replace(os.sep, "/") if part.lower().endswith(".gguf") else part
        except ValueError:                  # another drive on Windows: only the file name
            return os.path.basename(part)
    return "+".join(map(short, spec.split("+", 1)))


def located(name, folder):
    """Undo portable()."""
    return "+".join(os.path.normpath(os.path.join(folder, p)) if p.lower().endswith(".gguf") else p for p in name.split("+", 1))


def opener(spec, served=False):
    """Check the name now, and return a function that loads the model later."""
    if spec.startswith("hf:"):
        path, _, adapter = spec[3:].partition("+")
        return lambda: TransformersBackend(path, adapter=adapter or None)
    if served and not spec.partition("+")[0].lower().endswith(".gguf"):
        return lambda: OllamaBackend(spec)
    gguf, lora = _files(spec)
    for f in filter(None, (gguf, lora)):
        if not os.path.isfile(f):
            raise FileNotFoundError(f"model file not found: {f}")
    return lambda: LlamaServerBackend(gguf, lora=lora)


def needs_swap(before, after, reserve_gb=1.0):
    """True if the two models are unlikely to fit in free GPU memory together (or if that cannot be checked)."""
    if before.startswith("hf:") or after.startswith("hf:"):
        return True
    try:
        need = sum(os.path.getsize(_files(s)[0]) * 1.05 + 0.7e9 for s in (before, after))
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return need > int(out.split()[0]) * 2 ** 20 - reserve_gb * 1e9
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return True
