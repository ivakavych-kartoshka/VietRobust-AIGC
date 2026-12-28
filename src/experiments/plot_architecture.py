"""Generate an ultra-simple, intuitive left-to-right pipeline diagram for VietRobust-AIGC.

Designed so a reader understands the entire study in 3 seconds:
  Step 1 (Inputs) -> Step 2 (M1 Defense) -> Step 3 (3 Detectors) -> Step 4 (1% FPR Audit)
Large typography, generous whitespace, clean straight arrows, zero clutter.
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
        "mathtext.fontset": "stix",
        "figure.dpi": 300,
    }
)

# Soft, clean, readable palette
INK = "#111827"
SUB = "#475569"
ARROW = "#334155"

BLUE_BG = "#EFF6FF"
BLUE_BD = "#2563EB"

AMBER_BG = "#FFF7ED"
AMBER_BD = "#D97706"

TEAL_BG = "#F0FDF4"
TEAL_BD = "#15803D"

SLATE_BG = "#F8FAFC"
SLATE_BD = "#64748B"


def draw_box(
    ax: plt.Axes,
    x: float, y: float, w: float, h: float,
    title: str, subtitle: str,
    bg: str, bd: str,
    ls: str = "-",
    title_size: float = 12.2,
    sub_size: float = 9.8,
) -> None:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=bg, edgecolor=bd, linewidth=1.4, linestyle=ls, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h * 0.64, title,
        ha="center", va="center", fontsize=title_size, fontweight="bold", color=INK,
        linespacing=1.18, zorder=4,
    )
    ax.text(
        x + w / 2, y + h * 0.25, subtitle,
        ha="center", va="center", fontsize=sub_size, color=SUB,
        linespacing=1.22, zorder=4,
    )


def draw_step_label(ax: plt.Axes, x: float, w: float, y: float, label: str) -> None:
    ax.text(
        x + w / 2, y, label,
        ha="center", va="center", fontsize=10.5, fontweight="bold", color=SUB,
    )


def draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, ls: str = "-") -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.8,head_width=4.0",
        color=ARROW, linewidth=1.6, linestyle=ls, zorder=5,
    )
    ax.add_patch(arr)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.4, 4.3))
    ax.set_xlim(0.0, 12.4)
    ax.set_ylim(0.0, 4.3)
    ax.axis("off")

    # Column x-positions and widths (strict left-to-right flow)
    x1, w1 = 0.20, 2.55
    x2, w2 = 3.40, 2.25
    x3, w3 = 6.30, 2.65
    x4, w4 = 9.60, 2.60

    # Top step headers
    hy = 3.95
    draw_step_label(ax, x1, w1, hy, "1. Input Texts")
    draw_step_label(ax, x2, w2, hy, "2. Defense (M1)")
    draw_step_label(ax, x3, w3, hy, "3. Detectors")
    draw_step_label(ax, x4, w4, hy, "4. Audit & Results")

    # --- STEP 1: Inputs (Clean vs. Shifted) ---
    draw_box(
        ax, x1, 2.22, w1, 1.32,
        "Clean Texts", "FAIDSet-VI (38.6k)\nIn-Domain & Cross-Gen",
        bg=BLUE_BG, bd=BLUE_BD,
    )
    draw_box(
        ax, x1, 0.46, w1, 1.32,
        "Shifted Texts", "O1–O5 Orthographic Noise\n& 1k Collaborative Docs",
        bg=AMBER_BG, bd=AMBER_BD, ls="--",
    )

    # --- STEP 2: Optional Preprocessing / M1 ---
    draw_box(
        ax, x2, 1.28, w2, 1.44,
        "M1\nCanonicalizer", "NFC + Space Clean\n(Optional Defense)",
        bg=TEAL_BG, bd=TEAL_BD,
    )

    # --- STEP 3: Two Detector Paradigms ---
    draw_box(
        ax, x3, 2.22, w3, 1.32,
        "PhoBERT-v2", "Word-Segmented BPE\n(pyvi · 135M · 3 seeds)",
        bg=BLUE_BG, bd=BLUE_BD,
    )
    draw_box(
        ax, x3, 0.46, w3, 1.32,
        "XLM-R & mDeBERTa", "Multilingual SentencePiece\n(278M · 3 seeds)",
        bg=SLATE_BG, bd=SLATE_BD,
    )

    # --- STEP 4: Calibration & Evaluation ---
    draw_box(
        ax, x4, 2.22, w4, 1.32,
        "1% FPR Calibration", r"Frozen $\tau_{\mathrm{clean}}$ & Temp. M2" + "\n(Clean Validation)",
        bg=BLUE_BG, bd=BLUE_BD,
    )
    draw_box(
        ax, x4, 0.46, w4, 1.32,
        "Robustness Audit", "AUROC, TPR, ASR, ECE\nFertility & McNemar Test",
        bg=TEAL_BG, bd=TEAL_BD,
    )

    # --- SIMPLE, CLEAN STRAIGHT ARROWS (Left -> Right) ---
    # Step 1 -> Step 2
    draw_arrow(ax, x1 + w1 + 0.04, 2.88, x2 - 0.04, 2.25)
    draw_arrow(ax, x1 + w1 + 0.04, 1.12, x2 - 0.04, 1.75, ls="--")

    # Step 2 -> Step 3
    draw_arrow(ax, x2 + w2 + 0.04, 2.25, x3 - 0.04, 2.88)
    draw_arrow(ax, x2 + w2 + 0.04, 1.75, x3 - 0.04, 1.12)

    # Step 3 -> Step 4 (both encoders feed evaluation)
    draw_arrow(ax, x3 + w3 + 0.04, 2.88, x4 - 0.04, 2.88)
    draw_arrow(ax, x3 + w3 + 0.04, 1.12, x4 - 0.04, 1.12)

    # Step 4 internal: Calibration threshold applied down to Audit
    draw_arrow(ax, x4 + w4 / 2, 2.18, x4 + w4 / 2, 1.82)
    ax.text(x4 + w4 / 2 + 0.14, 2.00, r"apply $\tau$", ha="left", va="center", fontsize=9.6, color=SUB)

    fig.tight_layout(pad=0.12)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig0_architecture.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[Done] Saved simple 4-step architecture -> {FIG_DIR / 'fig0_architecture.pdf'}")


if __name__ == "__main__":
    main()
