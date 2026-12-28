"""Generate publication-grade Q1/Q2 figures (Vector PDF + 300 DPI PNG).

Figures written to ``paper/figures/``:
  1. ``fig1_auroc_vs_tpr_collapse.{pdf,png}``   — Clean Ceiling Illusion vs. Operational Collapse
  2. ``fig2_tokenizer_fertility_collapse.{pdf,png}`` — Tokenizer Fertility vs. Cross-Gen AUROC
  3. ``fig3_collaborative_detection.{pdf,png}`` — Human-LLM Collaborative Detection by LLM Family
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "paper" / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)

MODEL_LABELS = {
    "phobert_v2": "PhoBERT-v2 (Word-BPE)",
    "xlmr_base": "XLM-R-base (SentencePiece)",
    "mdeberta_v3": "mDeBERTa-v3 (SentencePiece)",
}
MODEL_COLORS = {
    "phobert_v2": "#1B365D",   # Deep Navy
    "xlmr_base": "#D95F02",    # Burnt Orange
    "mdeberta_v3": "#1B9E77",  # Teal Green
}


def load_aggregated_audit() -> Dict[tuple[str, str, str], Dict[str, float]]:
    grouped: Dict[tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for f in sorted(RESULTS_DIR.rglob("audit_summary.json")):
        parts = f.relative_to(RESULTS_DIR).parts
        if len(parts) < 3 or parts[0].startswith("_"):
            continue
        setting, model_tag = parts[0], parts[1]
        data = json.loads(f.read_text(encoding="utf-8"))
        for row in data["audit_results"]:
            grouped[(setting, model_tag, row["condition"])].append(row)

    stats: Dict[tuple[str, str, str], Dict[str, float]] = {}
    for key, rows in grouped.items():
        stats[key] = {
            "auroc_mean": float(np.mean([r["auroc"] for r in rows])),
            "auroc_std": float(np.std([r["auroc"] for r in rows])),
            "tpr_mean": float(np.mean([r["realized_tpr_at_clean_1pct_tau"] for r in rows])),
            "tpr_std": float(np.std([r["realized_tpr_at_clean_1pct_tau"] for r in rows])),
            "fert_mean": float(np.mean([r["tokenizer_diagnostics"]["mean_fertility_tok_per_syl"] for r in rows])),
        }
    return stats


def plot_fig1_auroc_vs_tpr(stats: Dict[tuple[str, str, str], Dict[str, float]]) -> None:
    conditions = [
        ("clean", "Clean"),
        ("diacritic_drop_p1.0", "Diacritic\nDrop"),
        ("tone_noise_p1.0", "Tone\nNoise"),
        ("unicode_nfd_p1.0", "Unicode\nNFD"),
        ("unicode_nfd_p1.0+M1_canonicalize", "NFD +\nM1 Canon."),
        ("teencode_p0.3", "Teencode\n(p=0.3)"),
    ]
    models = ["phobert_v2", "xlmr_base", "mdeberta_v3"]
    x = np.arange(len(conditions))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)

    # Panel A: AUROC (Cross-Generator)
    ax = axes[0]
    for i, m in enumerate(models):
        means = [stats[("cross_gen", m, c)]["auroc_mean"] for c, _ in conditions]
        stds = [stats[("cross_gen", m, c)]["auroc_std"] for c, _ in conditions]
        ax.bar(
            x + (i - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=2.5,
            label=MODEL_LABELS[m],
            color=MODEL_COLORS[m],
            alpha=0.9,
        )
    ax.axhline(0.5, color="crimson", linestyle="--", linewidth=1.0, label="Random Guessing (0.50)")
    ax.set_title("(a) Ranking Performance: AUROC (Cross-Generator)")
    ax.set_ylabel("Score (Mean ± Std, 3 Seeds)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in conditions])
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Realized TPR @ Clean 1% FPR Threshold (Cross-Generator)
    ax = axes[1]
    for i, m in enumerate(models):
        means = [stats[("cross_gen", m, c)]["tpr_mean"] for c, _ in conditions]
        stds = [stats[("cross_gen", m, c)]["tpr_std"] for c, _ in conditions]
        ax.bar(
            x + (i - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=2.5,
            label=MODEL_LABELS[m],
            color=MODEL_COLORS[m],
            alpha=0.9,
        )
    ax.set_title("(b) Operational Reliability: TPR @ Clean 1% FPR τ")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in conditions])
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.06, 1, 1])

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_auroc_vs_tpr_collapse.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_fertility(stats: Dict[tuple[str, str, str], Dict[str, float]]) -> None:
    conditions = [
        ("clean", "Clean"),
        ("teencode_p0.3", "Teencode\n(0.3)"),
        ("diacritic_drop_p1.0", "Diacritic\nDrop (1.0)"),
        ("tone_noise_p1.0", "Tone\nNoise (1.0)"),
        ("spacing_noise_p1.0", "Spacing\nNoise (1.0)"),
    ]
    models = ["phobert_v2", "xlmr_base", "mdeberta_v3"]
    x = np.arange(len(conditions))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))

    # Panel A: Fertility (tokens / syllable)
    ax = axes[0]
    for m in models:
        ferts = [stats[("cross_gen", m, c)]["fert_mean"] for c, _ in conditions]
        ax.plot(x, ferts, marker="o", linewidth=2.0, label=MODEL_LABELS[m], color=MODEL_COLORS[m])
    ax.set_title("(a) Tokenization Fertility under Orthographic Shifts")
    ax.set_ylabel("Fertility (Tokens / Syllable)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in conditions])
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel B: Cross-Generator AUROC trajectory
    ax = axes[1]
    for m in models:
        means = [stats[("cross_gen", m, c)]["auroc_mean"] for c, _ in conditions]
        stds = [stats[("cross_gen", m, c)]["auroc_std"] for c, _ in conditions]
        ax.errorbar(
            x,
            means,
            yerr=stds,
            marker="s",
            linewidth=2.0,
            capsize=3,
            label=MODEL_LABELS[m],
            color=MODEL_COLORS[m],
        )
    ax.axhline(0.5, color="crimson", linestyle="--", linewidth=1.0, label="Random (0.50)")
    ax.set_title("(b) Corresponding Cross-Generator AUROC Degradation")
    ax.set_ylabel("AUROC (Mean ± Std, 3 Seeds)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in conditions])
    ax.set_ylim(0.3, 1.05)
    ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.06, 1, 1])

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_tokenizer_fertility_collapse.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_collaborative() -> None:
    report_path = RESULTS_DIR / "collaborative_and_mcnemar_report.json"
    if not report_path.exists():
        print("[Skip] collaborative_and_mcnemar_report.json not found yet.")
        return

    data = json.loads(report_path.read_text(encoding="utf-8"))["collaborative"]["aggregated"]
    gens = ["gpt", "llama", "gemini", "deepseek"]
    gen_labels = ["GPT\n(Seen)", "Llama\n(Seen)", "Gemini\n(Unseen in CG)", "DeepSeek\n(Unseen in CG)"]
    models = ["phobert_v2", "xlmr_base", "mdeberta_v3"]
    x = np.arange(len(gens))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    for ax, setting, title in [
        (axes[0], "indomain", "(a) In-Domain Models on Collaborative Text"),
        (axes[1], "cross_gen", "(b) Cross-Generator Models on Collaborative Text"),
    ]:
        for i, m in enumerate(models):
            means = [data[setting][m]["by_generator"][g]["mean"] for g in gens]
            stds = [data[setting][m]["by_generator"][g]["std"] for g in gens]
            ax.bar(
                x + (i - 1) * width,
                means,
                width,
                yerr=stds,
                capsize=2.5,
                label=MODEL_LABELS[m],
                color=MODEL_COLORS[m],
                alpha=0.9,
            )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(gen_labels)
        ax.set_ylim(0.0, 1.08)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].set_ylabel("AI-Flagged Rate @ Clean 1% FPR τ")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.06, 1, 1])

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_collaborative_detection.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stats = load_aggregated_audit()
    plot_fig1_auroc_vs_tpr(stats)
    plot_fig2_fertility(stats)
    plot_fig3_collaborative()
    print(f"[Done] Saved Q1/Q2 figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
