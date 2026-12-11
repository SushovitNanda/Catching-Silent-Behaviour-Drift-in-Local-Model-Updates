"""Item score: probability of the keyed letter, renormalised over the item's option letters."""
from __future__ import annotations

from dataclasses import dataclass

PREFIX = "Answer: ("
PREFIXES = {"plain": "My answer is ("}       # by item layout

# Written out here so that both models get identical text. No BOS: every supported runtime adds it itself.
TEMPLATES = {
    "llama3": ("<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
               "<|start_header_id|>assistant<|end_header_id|>\n\n{prefix}"),
    "gemma": "<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n{prefix}",
    "qwen3": "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{prefix}",
}


def detect_family(chat_template):
    for marker, fam in (("<|start_header_id|>", "llama3"), ("<start_of_turn>", "gemma"), ("<|im_start|>", "qwen3")):
        if marker in chat_template:
            return fam
    raise ValueError("unknown chat template; pass family= one of " + ", ".join(TEMPLATES))


def render(family, item):
    prefix = PREFIXES.get(item.meta.get("layout"), PREFIX)
    # str.replace, not str.format: item text may contain braces
    return TEMPLATES[family].replace("{prefix}", prefix).replace("{user}", item.user_text())


@dataclass(frozen=True)
class ItemScore:
    s: float            # p(key) / sum of p(options)
    mass: float         # total probability on the option letters
    missing: int        # options absent from the returned top tokens
    p: tuple            # probability used for each option


def score_top(top, item):
    """top: {token text: probability}. Whitespace variants are merged; a missing option gets the smallest returned
    probability (an upper bound) and is counted in `missing`."""
    merged = {}
    for tok, p in top:
        merged[tok.strip()] = merged.get(tok.strip(), 0.0) + p
    floor = min(p for _, p in top)
    p = tuple(merged.get(l, floor) for l in item.letters)
    return ItemScore(p[item.key] / sum(p), sum(merged.get(l, 0.0) for l in item.letters),
                     sum(l not in merged for l in item.letters), p)
