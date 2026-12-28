"""Generate Figure 5: Baseline vs. Mitigation M3 (LOFO) Zero-Shot Cross-Transform Recovery."""

from __future__ import annotations

import json
from pathlib import Path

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
        "legend.fontsize": 8.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)


def load_3seed(root: Path, model_tag: str, cond: str, metric: str) -> tuple[float, float]:
    vals = []
    for s in (42, 102, 202):
        f = root / "cross_gen" / model_tag / f"seed_{s}" / "audit_summary.json"
        data = json.loads(f.read_text(encoding="utf-8"))
        for r in data["audit_results"]:
            if r["condition"] == cond:
                vals.append(float(r[metric]))
                break
    return float(np.mean(vals)), float(np.std(vals))


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    conds = [
        ("clean", "Clean"),
        ("diacritic_drop_p1.0", "Diacritic\n(Seen)"),
        ("tone_noise_p0.3", "Tone 0.3\n(Unseen)"),
        ("spacing_noise_p1.0", "Spacing\n(Unseen)"),
        ("teencode_p1.0", "Teencode\n(Unseen)"),
        ("unicode_nfd_p1.0", "NFD\n(Unseen)"),
    ]
    x = np.arange(len(conds))
    w = 0.20

    base_root = RESULTS_DIR
    m3_root = RESULTS_DIR / "mitigation_m3_lofo"

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), sharey=True)

    series = [
        ("PhoBERT-v2 (Baseline)", base_root, "phobert_v2", "#94A3B8", "//"),
        ("PhoBERT-v2 + M3 (LOFO)", m3_root, "phobert_v2", "#1B365D", ""),
        ("XLM-R (Baseline)", base_root, "xlmr_base", "#FDBA74", "//"),
        ("XLM-R + M3 (LOFO)", m3_root, "xlmr_base", "#D95F02", ""),
    ]

    for ax, metric, title in [
        (axes[0], "auroc", "(a) Cross-Generator AUROC: Baseline vs. M3-LOFO"),
        (axes[1], "realized_tpr_at_clean_1pct_tau", "(b) Operational TPR @ 1% FPR τ: Baseline vs. M3-LOFO"),
    ]:
        for i, (lbl, root, mtag, col, hatch) in enumerate(series):
            means, stds = [], []
            for c, _ in conds:
                mu, sd = load_3seed(root, mtag, c, metric)
                means.append(mu)
                stds.append(sd)
            ax.bar(
                x + (i - 1.5) * w,
                means,
                w,
                yerr=stds,
                capsize=2.0,
                label=lbl,
                color=col,
                edgecolor="#1E293B",
                linewidth=0.5,
                hatch=hatch,
                alpha=0.92,
            )
        if metric == "auroc":
            ax.axhline(0.5, color="crimson", ls="--", lw=1.0, label="Random (0.50)")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in conds])
        ax.set_ylim(0.0, 1.08)
        ax.grid(axis="y", ls=":", alpha=0.5)

    axes[0].set_ylabel("Score (Mean ± Std, 3 Seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=[0, 0.07, 1, 1])

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_m3_lofo_recovery.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[Done] Saved M3-LOFO recovery figure -> {FIG_DIR / 'fig4_m3_lofo_recovery.pdf'}")


if __name__ == "__main__":
    main()
