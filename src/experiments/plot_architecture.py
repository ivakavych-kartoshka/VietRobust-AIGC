"""Generate publication-grade vector architecture diagram for VietRobust-AIGC.

Outputs:
  - paper/figures/fig0_architecture.pdf (vector, embedded in paper)
  - paper/figures/fig0_architecture.png (300 DPI raster preview)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = PROJECT_ROOT / "paper" / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "figure.dpi": 300,
    }
)

NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#1B9E77"
ORANGE = "#D95F02"
PURPLE = "#6B46C1"
BG_LIGHT = "#F4F7FA"
BG_WARM = "#FFF7ED"
BG_TEAL = "#ECFDF5"
BG_PURPLE = "#F5F3FF"
BORDER = "#94A3B8"
DARK = "#1E293B"


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    facecolor: str = "#FFFFFF",
    edgecolor: str = NAVY,
    title_color: str = NAVY,
    lw: float = 1.2,
    title_size: float = 8.8,
    body_size: float = 7.6,
    rounding: float = 0.08,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.03,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    if body:
        ax.text(
            x + w / 2,
            y + h * 0.73,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.33,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color=DARK,
            linespacing=1.25,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )


def draw_stage_container(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    header: str,
    header_color: str,
    bg_color: str,
) -> None:
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor=bg_color,
        edgecolor=header_color,
        linewidth=1.3,
        linestyle="-",
        zorder=1,
    )
    ax.add_patch(outer)
    hdr_h = 0.42
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h),
        w,
        hdr_h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=header_color,
        edgecolor=header_color,
        linewidth=1.0,
        zorder=2,
    )
    ax.add_patch(hdr)
    ax.text(
        x + w / 2,
        y + h - hdr_h / 2,
        header,
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="white",
        zorder=3,
    )


def draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = NAVY,
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.2, 5.0))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-0.20, 4.72)
    ax.axis("off")

    # --- Stage 1: Leak-Free Data Curation ---
    draw_stage_container(ax, 0.15, 0.25, 2.55, 4.25, "1. Leak-Free Data Curation", NAVY, BG_LIGHT)
    draw_box(
        ax, 0.32, 3.05, 2.21, 0.85,
        "FAIDSet-VI Raw Audit",
        "46,542 VI docs → 38,562 clean\n(40–600 syl, SHA-256 dedup)",
        edgecolor=NAVY,
    )
    draw_box(
        ax, 0.32, 1.85, 2.21, 0.90,
        "Source-Group Splits (0% Leak)",
        "• In-Domain (5k, 4 LLMs)\n• Cross-Gen (GPT+Llama →\n  unseen Gemini+DeepSeek)",
        edgecolor=BLUE, title_color=BLUE,
    )
    draw_box(
        ax, 0.32, 0.50, 2.21, 1.00,
        "Collaborative Shift Test",
        "1,000 Human–LLM docs\n(GPT, Llama, Gemini,\nDeepSeek; official test)",
        facecolor="#FFFFFF", edgecolor=PURPLE, title_color=PURPLE,
    )
    draw_arrow(ax, 1.425, 3.03, 1.425, 2.79, color=NAVY)

    # --- Stage 2: Controlled Perturbation & Mitigation ---
    draw_stage_container(ax, 3.05, 0.25, 2.70, 4.25, "2. Controlled Shift & M1", ORANGE, BG_WARM)
    draw_box(
        ax, 3.22, 3.25, 2.36, 0.65,
        "Clean Evaluation Path",
        "Unperturbed NFC test texts\n(In-Domain / Cross-Gen)",
        edgecolor=NAVY, title_color=NAVY,
    )
    draw_box(
        ax, 3.22, 1.55, 2.36, 1.45,
        "Orthographic Suite (O1–O5)",
        "Deterministic (seed, $p \\in \\{0.3, 1.0\\}$):\nO1 Diacritic Drop  |  O2 Tone Noise\nO3 Unicode NFD   |  O4 Spacing\nO5 Controlled Teencode",
        edgecolor=ORANGE, title_color=ORANGE,
    )
    draw_box(
        ax, 3.22, 0.50, 2.36, 0.78,
        "Mitigation M1 (Pre-Inference)",
        "NFC Normalize + Strip ZWSP\n+ Collapse Whitespace",
        facecolor=BG_TEAL, edgecolor=TEAL, title_color=TEAL,
    )
    draw_arrow(ax, 4.40, 1.53, 4.40, 1.32, color=TEAL, ls="--")

    # --- Stage 3: Dual-Paradigm Encoders & Tokenizer Probe ---
    draw_stage_container(ax, 6.10, 0.25, 2.85, 4.25, "3. Dual-Paradigm Detectors", TEAL, BG_TEAL)
    draw_box(
        ax, 6.27, 2.95, 2.51, 0.95,
        "Word-Segmented BPE",
        "pyvi.ViTokenizer (auto-NFC)\n→ PhoBERT-base-v2 (135M)\n3 seeds, FP16, max_len=256",
        edgecolor=NAVY, title_color=NAVY,
    )
    draw_box(
        ax, 6.27, 1.72, 2.51, 0.98,
        "Multilingual SentencePiece",
        "• XLM-R-base (278M)\n• mDeBERTa-v3-base (278M)\n3 seeds, FP16, max_len=256",
        edgecolor=TEAL, title_color=TEAL,
    )
    draw_box(
        ax, 6.27, 0.50, 2.51, 0.95,
        "Tokenizer Diagnostics (RQ3)",
        "• Fertility (tokens / syllable)\n• OOV (<unk>) & Truncation %\n• NFD Normalization Asymmetry",
        facecolor="#FFFFFF", edgecolor=ORANGE, title_color=ORANGE,
    )

    # --- Stage 4: Operational Calibration & Audit ---
    draw_stage_container(ax, 9.30, 0.25, 2.75, 4.25, "4. Calibration & Audit", PURPLE, BG_PURPLE)
    draw_box(
        ax, 9.47, 2.92, 2.41, 0.98,
        "Clean Val Calibration (RQ4)",
        "• Frozen 1% FPR $\\tau_{\\mathrm{clean}}$\n• Mitigation M2: Temp Scaling\n  $T^* = \\arg\\min\\,\\mathrm{NLL}(z/T, y)$",
        edgecolor=PURPLE, title_color=PURPLE,
    )
    draw_box(
        ax, 9.47, 1.65, 2.41, 1.02,
        "Robustness & Drift Metrics",
        "• AUROC (95% Bootstrap CI)\n• Realized TPR / FPR @ $\\tau_{\\mathrm{clean}}$\n• ASR & ECE (15 bins)",
        edgecolor=NAVY, title_color=NAVY,
    )
    draw_box(
        ax, 9.47, 0.50, 2.41, 0.88,
        "Statistical Validation",
        "• 3-Seed Mean ± Std (18 runs)\n• Pooled McNemar's Test\n  (N = 3,000 paired preds)",
        edgecolor=BLUE, title_color=BLUE,
    )
    draw_arrow(ax, 10.675, 2.90, 10.675, 2.71, color=PURPLE)
    draw_arrow(ax, 10.675, 1.63, 10.675, 1.42, color=NAVY)

    # --- Inter-Stage Arrows ---
    # Stage 1 -> Stage 2
    draw_arrow(ax, 2.55, 2.45, 3.20, 3.55, color=NAVY, rad=-0.08)
    draw_arrow(ax, 2.55, 2.25, 3.20, 2.25, color=ORANGE)
    # Collaborative -> Stage 3 routed cleanly underneath Stage 2 (no overlap)
    ax.plot([1.425, 1.425, 7.52, 7.52], [0.47, 0.04, 0.04, 0.22],
            color=PURPLE, linestyle="--", linewidth=1.35, zorder=5)
    draw_arrow(ax, 7.52, 0.14, 7.52, 0.25, color=PURPLE, lw=1.35)
    ax.text(4.45, -0.10, "Direct Evaluation Path: 1,000 Human–LLM Collaborative Docs (evaluated at frozen $\\tau_{\\mathrm{clean}}$)",
            ha="center", va="center", fontsize=7.8, style="italic", color=PURPLE)

    # Stage 2 -> Stage 3
    draw_arrow(ax, 5.60, 3.55, 6.25, 3.42, color=NAVY)
    draw_arrow(ax, 5.60, 2.25, 6.25, 2.22, color=ORANGE)
    draw_arrow(ax, 5.60, 0.89, 6.25, 1.00, color=TEAL)

    # Stage 3 -> Stage 4
    draw_arrow(ax, 8.80, 3.42, 9.45, 3.42, color=NAVY)
    draw_arrow(ax, 8.80, 2.20, 9.45, 2.20, color=TEAL)
    draw_arrow(ax, 8.80, 0.96, 9.45, 0.96, color=ORANGE, ls="--")

    fig.tight_layout(pad=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig0_architecture.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[Done] Saved architecture diagram -> {FIG_DIR / 'fig0_architecture.pdf'}")


if __name__ == "__main__":
    main()
