"""Generate a clean, academic-minimalist vector architecture diagram with large typography.

Tuned specifically for Springer LNNS 122mm text width (figsize 8.8 x 4.2 in,
11.5–12.5pt bold titles, 9.8–10.2pt body) so every word is crisp and effortless
to read on the compiled PDF page without zooming.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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

# Academic Minimalist Palette (Monochrome Charcoal/Slate + Single Deep Navy Accent)
INK = "#111827"
SUB = "#374151"
BORDER = "#334155"
DIVIDER = "#CBD5E1"
BG_SOFT = "#F8FAFC"
ACCENT = "#1E3A5F"
ACCENT_BG = "#EDF2F7"


def draw_header(ax: plt.Axes, x: float, y: float, w: float, num: str, label: str) -> None:
    ax.text(x, y + 0.12, num, ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=ACCENT)
    ax.text(x + 0.34, y + 0.12, label, ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
    ax.plot([x, x + w], [y + 0.04, y + 0.04], color=INK, linewidth=1.2)


def draw_box(
    ax: plt.Axes,
    x: float, y: float, w: float, h: float,
    title: str, body: str,
    fill: str = "#FFFFFF",
    border: str = BORDER,
    lw: float = 1.05,
    ls: str = "-",
    title_color: str = INK,
    title_y: float = 0.67,
    body_y: float = 0.27,
) -> None:
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.07",
        facecolor=fill, edgecolor=border, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2, y + h * title_y, title,
        ha="center", va="center", fontsize=11.6, fontweight="bold", color=title_color,
        linespacing=1.15, zorder=4,
    )
    ax.text(
        x + w / 2, y + h * body_y, body,
        ha="center", va="center", fontsize=9.6, color=SUB,
        linespacing=1.24, zorder=4,
    )


def draw_arrow(
    ax: plt.Axes,
    x1: float, y1: float, x2: float, y2: float,
    color: str = BORDER, lw: float = 1.25, ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.8,head_width=3.3",
        color=color, linewidth=lw, linestyle=ls, zorder=6,
    )
    ax.add_patch(arr)


def draw_mini_threshold(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> None:
    ax.plot([x0, x0 + w], [y0, y0], color=SUB, lw=0.8, zorder=4)
    t = np.linspace(0, 1, 40)
    y_h = np.exp(-((t - 0.27) / 0.14) ** 2) * h * 0.85
    y_a = np.exp(-((t - 0.73) / 0.14) ** 2) * h * 0.85
    ax.fill_between(x0 + t * w, y0, y0 + y_h, color=SUB, alpha=0.14, zorder=4)
    ax.fill_between(x0 + t * w, y0, y0 + y_a, color=ACCENT, alpha=0.24, zorder=4)
    ax.plot(x0 + t * w, y0 + y_h, color=SUB, lw=0.9, zorder=5)
    ax.plot(x0 + t * w, y0 + y_a, color=ACCENT, lw=1.0, zorder=5)
    tx = x0 + 0.56 * w
    ax.plot([tx, tx], [y0, y0 + h * 0.96], color=INK, lw=1.0, ls="--", zorder=6)
    ax.text(tx + 0.03, y0 + h * 0.86, r"$\tau_{1\%}$", fontsize=8.2, fontweight="bold", color=INK, zorder=6)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.0, 4.25))
    ax.set_xlim(0.0, 9.0)
    ax.set_ylim(0.0, 4.25)
    ax.axis("off")

    # 4 balanced columns
    x1, w1 = 0.12, 1.92
    x2, w2 = 2.40, 1.82
    x3, w3 = 4.58, 2.02
    x4, w4 = 6.96, 1.92

    # Subtle vertical dotted column dividers
    for vx in (2.22, 4.40, 6.78):
        ax.plot([vx, vx], [0.22, 4.02], color=DIVIDER, lw=0.85, ls=":", zorder=1)

    # Top minimalist stage headers
    hy = 3.74
    draw_header(ax, x1, hy, w1, "01", "DATA")
    draw_header(ax, x2, hy, w2, "02", "DEFENSE")
    draw_header(ax, x3, hy, w3, "03", "ENCODERS")
    draw_header(ax, x4, hy, w4, "04", "AUDIT")

    # =========================================================================
    # 01: DATA (Clean vs. Shifted)
    # =========================================================================
    draw_box(
        ax, x1, 2.18, w1, 1.32,
        "Clean Splits", "FAIDSet-VI (38.6k)\nIn-Dom. & Cross-Gen",
        fill="#FFFFFF",
    )
    draw_box(
        ax, x1, 0.38, w1, 1.32,
        "Shifted Inputs", "O1–O5 Noise\n& 1k Collab. Docs",
        fill=BG_SOFT, ls="--",
    )

    # =========================================================================
    # 02: DEFENSE (M1) + Optional Direct Bypass
    # =========================================================================
    draw_box(
        ax, x2, 1.32, w2, 1.40,
        "M1\nCanonicalizer", "NFC + Space Clean\n100% NFD Recovery",
        fill=ACCENT_BG, border=ACCENT, lw=1.25, title_color=ACCENT,
        title_y=0.66, body_y=0.24,
    )
    ax.text(
        x2 + w2 / 2, 0.88, "Optional pre-inference\n(compare raw vs. M1)",
        ha="center", va="center", fontsize=8.6, style="italic", color=SUB, linespacing=1.2,
    )

    # =========================================================================
    # 03: DUAL-PARADIGM ENCODERS + PROBE
    # =========================================================================
    draw_box(
        ax, x3, 2.40, w3, 1.10,
        "PhoBERT-v2", "Word-BPE (pyvi) · 135M",
        fill="#FFFFFF", border=ACCENT, lw=1.2, title_color=ACCENT,
        title_y=0.66, body_y=0.28,
    )
    draw_box(
        ax, x3, 1.16, w3, 1.04,
        "SentencePiece", "XLM-R & mDeBERTa",
        fill="#FFFFFF",
        title_y=0.66, body_y=0.28,
    )
    draw_box(
        ax, x3, 0.24, w3, 0.72,
        "Tokenizer Probe", "Fertility & NFD Shift",
        fill=BG_SOFT,
        title_y=0.66, body_y=0.26,
    )

    # =========================================================================
    # 04: 1% FPR CALIBRATION & STATISTICAL AUDIT
    # =========================================================================
    # Top calibration box with clean minimalist threshold curve
    rect_cal = FancyBboxPatch(
        (x4, 2.16), w4, 1.34,
        boxstyle="round,pad=0.0,rounding_size=0.07",
        facecolor=ACCENT_BG, edgecolor=ACCENT, linewidth=1.25, zorder=3,
    )
    ax.add_patch(rect_cal)
    ax.text(x4 + w4 / 2, 3.27, "1% FPR Gate", ha="center", va="center",
            fontsize=11.6, fontweight="bold", color=ACCENT, zorder=4)
    ax.text(x4 + w4 / 2, 2.97, r"Frozen $\tau_{\mathrm{clean}}$ & M2", ha="center", va="center",
            fontsize=9.5, color=SUB, zorder=4)
    draw_mini_threshold(ax, x4 + 0.30, 2.26, w4 - 0.60, 0.54)

    draw_box(
        ax, x4, 0.38, w4, 1.34,
        "Audit Verdict", "AUROC, TPR, ASR, ECE\n3 Seeds · McNemar",
        fill="#FFFFFF",
        title_y=0.67, body_y=0.28,
    )

    # =========================================================================
    # CLEAN STRAIGHT ARROWS (Zero Overlap)
    # =========================================================================
    # 01 -> 02
    draw_arrow(ax, x1 + w1 + 0.03, 2.74, x2 - 0.03, 2.22)
    draw_arrow(ax, x1 + w1 + 0.03, 1.14, x2 - 0.03, 1.78, ls="--")

    # 02 -> 03
    draw_arrow(ax, x2 + w2 + 0.03, 2.24, x3 - 0.03, 2.88, color=ACCENT)
    draw_arrow(ax, x2 + w2 + 0.03, 1.82, x3 - 0.03, 1.70)

    # 03 -> 04
    draw_arrow(ax, x3 + w3 + 0.03, 2.92, x4 - 0.03, 2.86, color=ACCENT)
    draw_arrow(ax, x3 + w3 + 0.03, 1.66, x4 - 0.03, 1.24)
    draw_arrow(ax, x3 + w3 + 0.03, 0.60, x4 - 0.03, 0.78, ls="--")

    # 04 internal: Gate -> Verdict
    draw_arrow(ax, x4 + w4 / 2, 2.13, x4 + w4 / 2, 1.75, color=ACCENT)
    ax.text(x4 + w4 / 2 + 0.09, 1.94, r"apply $\tau$", ha="left", va="center", fontsize=9.0, color=ACCENT)

    fig.tight_layout(pad=0.08)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig0_architecture.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[Done] Saved large-type minimalist architecture -> {FIG_DIR / 'fig0_architecture.pdf'}")


if __name__ == "__main__":
    main()
