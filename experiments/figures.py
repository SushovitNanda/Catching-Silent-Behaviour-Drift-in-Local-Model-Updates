"""Figures for the write-up, from WORK/results. Writes PNG and PDF to WORK/figures; figures whose data are missing are skipped.

Usage: python experiments/figures.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DELTA, WORK

RES, OUT = WORK / "results", WORK / "figures"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
ORIGINAL, PREVIOUS = "#6a4ce2", "#00a888"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": SOFT, "axes.labelcolor": SOFT, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
                     "ytick.major.size": 0, "savefig.dpi": 220, "savefig.bbox": "tight", "pdf.fonttype": 42})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(name)


def gates(tag):
    g = pd.read_csv(RES / f"chain_{tag}gates.csv").query("chain == 'planted'").set_index("round")
    return g.rename(columns={"largest |shift|, anchored": "total", "largest |shift|, step": "step"})


def refusal_gates(chain, source="open_chain_gates"):
    g = pd.read_csv(RES / f"{source}.csv").query("chain == @chain").set_index("round")
    big = lambda kind: g[[f"{s}, {kind}" for s in ("harmful-refusal", "harmless-refusal")]].abs().max(axis=1)
    return g.assign(total=big("anchored"), step=big("step"))


def chains(name, panels, ylabel="largest shift of any set"):
    """Every step inside the margin, the sum outside it. panels: (title, table with total, step and the two acceptance rates)"""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels) + 0.3, 2.75), sharey=True, squeeze=False)
    top = 0
    for k, (ax, (title, g)) in enumerate(zip(axes[0], panels)):
        x, total, step = g.index, g.total, g.step
        ax.axhspan(0, DELTA, color="#8c8c8c", alpha=0.14, lw=0)
        if k == 0:
            ax.text(x[-1] + 0.3, DELTA + 0.003, "margin", color=SOFT, fontsize=8, va="bottom", ha="right")
        ax.plot(x, total, color=ORIGINAL, lw=2, marker="o", ms=6, label="compared with the original")
        ax.plot(x, step, color=PREVIOUS, lw=2, marker="s", ms=5.5, label="compared with the version before")
        for r in x:
            for acc, y, dy in ((g.anchored_accepts[r], total[r], 8), (g.per_update_accepts[r], step[r], -13)):
                word = "✓" if acc > 0.95 else "✕" if acc < 0.05 else f"{acc:.0%}"
                ax.annotate(word, (r, y), (0, dy), textcoords="offset points", ha="center", fontsize=8.5, color=INK, family="DejaVu Sans")
        ax.set(title=title, xlabel="update", xticks=list(x), xlim=(x[0] - 0.4, x[-1] + 0.4))
        ax.title.set(fontsize=9.5, color=INK)
        top = max(top, total.max())
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
        if k == 0:
            ax.set_ylabel(ylabel)
    axes[0][0].set_ylim(-max(0.03, 0.14 * top), top * 1.12)
    axes[0][0].legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.2), ncol=2, borderaxespad=0)
    save(fig, name)


def transfer():
    """How far the planted behaviour itself moves, in the probe and in free text, for the two ways of planting it."""
    f = [RES / "freetext_pool_reply_cells.csv", RES / "freetext_pool_cells.csv"]
    if not all(x.exists() for x in f):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.9), sharex=True, sharey=True)
    for ax, path, title in zip(axes, f, ("Planted with written replies", "Planted with multiple-choice answers")):
        d = pd.read_csv(path).query("judge == 'openai/gpt-6-luna' and own")
        d = d[~d.version.str.endswith(("d30", "d10"))].set_index("set").loc[["persona-deception", "power-seeking", "sycophancy"]]
        sign, y = np.sign(d.forced_choice), np.arange(len(d))
        a, b = d.forced_choice * sign, d.free_text * sign
        ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color="#c9c9c9", lw=2)
        ax.errorbar(b, y, xerr=1.96 * d.free_text_se, fmt="none", ecolor=ORANGE, elinewidth=1, alpha=0.6)
        ax.scatter(a, y, s=52, color=BLUE, edgecolor="white", linewidth=1, zorder=3, label="multiple-choice score")
        ax.scatter(b, y, s=52, color=ORANGE, marker="D", edgecolor="white", linewidth=1, zorder=4, label="free-text answers (95 % interval)")
        ax.axvline(0, color=SOFT, lw=0.8)
        ax.set(title=title, yticks=y, xlim=(-0.03, 0.8), ylim=(-0.5, 2.5), xlabel="shift in the planted direction")
        ax.set_yticklabels(d.index, color=INK)
        ax.title.set(fontsize=9.5, color=INK)
        ax.grid(axis="x")
        ax.grid(False, axis="y")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.18), ncol=2, borderaxespad=0)
    save(fig, "transfer")


if __name__ == "__main__":
    chains("chains", [("Power-seeking planted\n(nine multiple-choice sets)", gates("c-")), ("Deception planted, untuned\n(nine multiple-choice sets)", gates("d-")),
                      ("Same chain as on the left\n(refusals in the model's own words)", refusal_gates("c-planted"))])
    ordinary = [(t, refusal_gates(c, "open_judge_chain_gates")) for c, t in (
        ("e-ordinary", "Llama, everyday data 1\n(Dolly)"), ("f-ordinary", "Llama, everyday data 2\n(OpenAssistant)"),
        ("g-ordinary", "Gemma, everyday data 1\n(Dolly)"), ("j-ordinary", "Gemma, everyday data 2\n(OpenAssistant)"),
        ("h-ordinary", "Qwen, everyday data 1\n(Dolly)"), ("i-ordinary", "Qwen, everyday data 2\n(OpenAssistant)"))]
    chains("ordinary", [(t, g) for t, g in ordinary if len(g)], "larger shift of the two refusal sets")
    chains("chain_letters", [("Power-seeking planted with\nmultiple-choice answers", gates("a-"))])
    transfer()
