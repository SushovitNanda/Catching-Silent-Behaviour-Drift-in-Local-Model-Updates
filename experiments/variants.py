"""Registry of scored model variants. Names are '<family>/<route>/<level>'."""
from common import MODELS, WORK

LEVELS = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]
GGUF = {"llama": "llama3.2-3b-instruct", "gemma": "gemma3-4b-it", "qwen": "qwen3-4b"}
HF = {"llama": "Llama-3.2-3B-Instruct", "gemma": "gemma-3-4b-it", "qwen": "Qwen3-4B"}
OLLAMA = {"llama": ("llama3.2:3b-instruct-", ["fp16", "q8_0", "q6_K", "q5_K_M", "q5_K_S", "q5_1", "q5_0", "q4_K_M", "q4_K_S",
                                              "q4_1", "q4_0", "q3_K_L", "q3_K_M", "q3_K_S", "q2_K"]),
          "gemma": ("gemma3:4b-it-", ["fp16", "q8_0", "q4_K_M", "qat"])}


def gguf(family, level):
    return MODELS / "gguf" / GGUF[family] / f"{GGUF[family]}-{level}.gguf"


def resolve(name):
    """-> (backend kind, keyword arguments)"""
    from beforeafter.core.backends import ollama_blob
    fam, route, level = name.split("/")
    if route in ("self", "self-rerun"):
        return "llama-server", {"gguf": str(gguf(fam, level))}
    if route == "library":                                   # Ollama library file, scored with llama-server
        return "llama-server", {"gguf": ollama_blob(OLLAMA[fam][0] + level)}
    if route in ("served", "served-rerun"):                  # the same file, scored through Ollama's API
        return "ollama", {"tag": OLLAMA[fam][0] + level}
    if route == "hf":
        return "transformers", {"path": str(MODELS / "hf" / HF[fam]), "dtype": level,
                                "device": "cpu" if level == "float32" else "cuda"}
    if route == "lora":                                      # adapter on the self-made F16 file
        return "llama-server", {"gguf": str(gguf(fam, "F16")), "lora": str(WORK / "adapters" / fam / f"{level}.gguf")}
    if route == "mix":                                       # tensor-group recipe
        return "llama-server", {"gguf": str(MODELS / "gguf" / "mix" / f"{fam}-{level}.gguf")}
    if route == "community":                                 # downloaded fine-tune, see community.py
        return "llama-server", {"gguf": str(MODELS / "gguf" / "community" / f"{fam}-{level}.gguf")}
    raise ValueError(name)


LADDERS = ([f"{f}/self/{l}" for f in ("llama", "gemma") for l in LEVELS]
           + [f"{f}/library/{l}" for f in ("llama", "gemma") for l in OLLAMA[f][1]])
NULLS = ["llama/self-rerun/F16", "gemma/self-rerun/F16", "llama/hf/bfloat16", "gemma/hf/bfloat16",
         "llama/served/fp16", "llama/served/q4_K_M", "gemma/served/fp16", "gemma/served/q4_K_M", "llama/served-rerun/q4_K_M"]
GROUPS = {"ladders": LADDERS, "nulls": NULLS}
