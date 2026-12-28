"""Generate a publication-grade (Springer / Nature style) vector architecture diagram.

Features:
  - Soft elevation shadows + left-accented white cards on subtle stage zones
  - Custom vector icons (database cylinder, transformer stacks, shield, threshold curve)
  - Clean orthogonal & curved routing with zero text overlap
  - Outputs Vector PDF + 300 DPI PNG at `paper/figures/fig0_architecture.{pdf,png}`
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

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

# Refined Springer / Nature Academic Palette
SLATE_900 = "#0F172A"
SLATE_700 = "#334155"
SLATE_500 = "#64748B"
SLATE_200 = "#E2E8F0"
SLATE_100 = "#F1F5F9"
SLATE_50 = "#F8FAFC"

ROYAL_BLUE = "#1D4ED8"
BLUE_TINT = "#EFF6FF"
TEAL = "#0F766E"
TEAL_TINT = "#F0FDFA"
AMBER = "#B45309"
AMBER_TINT = "#FFFBEB"
ROSE = "#9F1239"
ROSE_TINT = "#FFF1F2"
INDIGO = "#4338CA"
INDIGO_TINT = "#EEF2FF"


def draw_zone(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    step_num: str,
    title: str,
    accent: str,
    tint: str,
) -> None:
    # Subtle rounded background panel
    panel = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=tint, edgecolor=SLATE_200, linewidth=1.0, zorder=1,
    )
    ax.add_patch(panel)

    # Numbered circular step badge
    cx, cy = x + 0.28, y + h - 0.28
    badge = Circle((cx, cy), 0.17, facecolor=accent, edgecolor="white", linewidth=1.2, zorder=4)
    ax.add_patch(badge)
    ax.text(cx, cy, step_num, ha="center", va="center", fontsize=8.8, fontweight="bold", color="white", zorder=5)

    # Stage title
    ax.text(
        x + 0.54, cy, title,
        ha="left", va="center", fontsize=9.2, fontweight="bold", color=SLATE_900, zorder=4,
    )
    # Subtle divider under stage header
    ax.plot([x + 0.14, x + w - 0.14], [y + h - 0.52, y + h - 0.52], color=SLATE_200, linewidth=0.9, zorder=2)


def draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    accent: str,
    facecolor: str = "#FFFFFF",
    edgecolor: str = SLATE_200,
    left_bar: bool = True,
) -> None:
    # Soft drop shadow
    shadow = FancyBboxPatch(
        (x + 0.035, y - 0.04), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.09",
        facecolor=SLATE_900, edgecolor="none", alpha=0.07, zorder=2,
    )
    ax.add_patch(shadow)
    # Main card
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.09",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=0.95, zorder=3,
    )
    ax.add_patch(card)
    # Left accent stripe
    if left_bar:
        bar = FancyBboxPatch(
            (x + 0.01, y + 0.06), 0.065, h - 0.12,
            boxstyle="round,pad=0.0,rounding_size=0.03",
            facecolor=accent, edgecolor="none", zorder=4,
        )
        ax.add_patch(bar)


def draw_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    bg: str,
    fg: str,
    fontsize: float = 7.1,
) -> None:
    pill = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.06",
        facecolor=bg, edgecolor=fg, linewidth=0.65, zorder=5,
    )
    ax.add_patch(pill)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color=fg, zorder=6)


def draw_db_icon(ax: plt.Axes, cx: float, cy: float, color: str) -> None:
    w, h = 0.28, 0.24
    rect = Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=BLUE_TINT, edgecolor=color, lw=1.0, zorder=5)
    ax.add_patch(rect)
    top = Ellipse((cx, cy + h / 2), w, 0.09, facecolor="#DBEAFE", edgecolor=color, lw=1.0, zorder=6)
    bot = Ellipse((cx, cy - h / 2), w, 0.09, facecolor=BLUE_TINT, edgecolor=color, lw=1.0, zorder=4)
    ax.add_patch(bot)
    ax.add_patch(top)
    ax.plot([cx - w / 2, cx + w / 2], [cy, cy], color=color, lw=0.7, alpha=0.6, zorder=6)


def draw_layers_icon(ax: plt.Axes, cx: float, cy: float, color: str) -> None:
    for dy, alpha in [(-0.09, 0.35), (0.0, 0.65), (0.09, 1.0)]:
        pts = [
            (cx, cy + dy + 0.08),
            (cx + 0.16, cy + dy),
            (cx, cy + dy - 0.08),
            (cx - 0.16, cy + dy),
        ]
        poly = Polygon(pts, closed=True, facecolor=color, edgecolor="white", lw=0.7, alpha=alpha, zorder=5)
        ax.add_patch(poly)


def draw_shield_icon(ax: plt.Axes, cx: float, cy: float, color: str) -> None:
    pts = [
        (cx, cy + 0.16),
        (cx + 0.14, cy + 0.10),
        (cx + 0.12, cy - 0.05),
        (cx, cy - 0.15),
        (cx - 0.12, cy - 0.05),
        (cx - 0.14, cy + 0.10),
    ]
    shield = Polygon(pts, closed=True, facecolor=color, edgecolor="white", lw=0.8, alpha=0.92, zorder=5)
    ax.add_patch(shield)
    ax.plot([cx - 0.05, cx - 0.01, cx + 0.06], [cy - 0.01, cy - 0.05, cy + 0.05],
            color="white", lw=1.4, solid_capstyle="round", zorder=6)


def draw_mini_roc(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> None:
    # Mini calibration / threshold curve inside calibration card
    ax.plot([x0, x0 + w], [y0, y0], color=SLATE_500, lw=0.7, zorder=5)
    ax.plot([x0, x0], [y0, y0 + h], color=SLATE_500, lw=0.7, zorder=5)
    t = np.linspace(0, 1, 30)
    # Bell curves for Human (left) and AI (right)
    y_h = np.exp(-((t - 0.25) / 0.14) ** 2) * h * 0.85
    y_a = np.exp(-((t - 0.75) / 0.14) ** 2) * h * 0.85
    ax.fill_between(x0 + t * w, y0, y0 + y_h, color=ROYAL_BLUE, alpha=0.22, zorder=5)
    ax.fill_between(x0 + t * w, y0, y0 + y_a, color=ROSE, alpha=0.22, zorder=5)
    ax.plot(x0 + t * w, y0 + y_h, color=ROYAL_BLUE, lw=0.9, zorder=6)
    ax.plot(x0 + t * w, y0 + y_a, color=ROSE, lw=0.9, zorder=6)
    # 1% FPR threshold line
    tx = x0 + 0.56 * w
    ax.plot([tx, tx], [y0, y0 + h * 0.95], color=INDIGO, lw=1.1, ls="--", zorder=7)
    ax.text(tx + 0.03, y0 + h * 0.88, r"$\tau_{1\%}$", fontsize=6.8, color=INDIGO, fontweight="bold", zorder=7)


def draw_arrow(
    ax: plt.Axes,
    x1: float, y1: float, x2: float, y2: float,
    color: str = SLATE_700, lw: float = 1.35, ls: str = "-", rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.2,head_width=2.9",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=7,
    )
    ax.add_patch(arr)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.6, 5.4))
    ax.set_xlim(0.0, 12.6)
    ax.set_ylim(-0.22, 5.18)
    ax.axis("off")

    # =========================================================================
    # STAGE 1: Leak-Free Corpus Curation
    # =========================================================================
    draw_zone(ax, 0.12, 0.25, 2.72, 4.78, "1", "Leak-Free Data Curation", ROYAL_BLUE, BLUE_TINT)

    # Card 1A: FAIDSet-VI Raw Audit
    draw_card(ax, 0.26, 3.42, 2.44, 0.92, ROYAL_BLUE)
    draw_db_icon(ax, 0.58, 3.88, ROYAL_BLUE)
    ax.text(0.84, 4.10, "FAIDSet-VI Audit", ha="left", va="center", fontsize=8.4, fontweight="bold", color=SLATE_900, zorder=5)
    ax.text(0.84, 3.74, "46,542 raw → 38,562 clean\n40–600 syl · SHA-256 dedup\n0% source-group leakage",
            ha="left", va="center", fontsize=7.1, color=SLATE_700, linespacing=1.22, zorder=5)

    # Card 1B: Core Splits
    draw_card(ax, 0.26, 1.98, 2.44, 1.16, ROYAL_BLUE)
    ax.text(0.42, 2.94, "Controlled Benchmark Splits", ha="left", va="center", fontsize=8.3, fontweight="bold", color=ROYAL_BLUE, zorder=5)
    ax.text(0.42, 2.44, "• In-Domain (5k): 50% Human / 50% AI\n   balanced across 4 LLM families\n• Cross-Gen (5k): Train GPT+Llama\n   → Unseen Test Gemini+DeepSeek",
            ha="left", va="center", fontsize=7.0, color=SLATE_700, linespacing=1.28, zorder=5)

    # Card 1C: Collaborative Test
    draw_card(ax, 0.26, 0.45, 2.44, 1.18, INDIGO)
    ax.text(0.42, 1.42, "Human–LLM Collaborative", ha="left", va="center", fontsize=8.3, fontweight="bold", color=INDIGO, zorder=5)
    ax.text(0.42, 0.94, "1,000 official test documents\n(partial human editing across\nGPT, Llama, Gemini, DeepSeek)",
            ha="left", va="center", fontsize=7.1, color=SLATE_700, linespacing=1.25, zorder=5)

    draw_arrow(ax, 1.48, 3.40, 1.48, 3.17, color=ROYAL_BLUE)

    # =========================================================================
    # STAGE 2: Controlled Perturbation & Mitigation M1
    # =========================================================================
    draw_zone(ax, 3.16, 0.25, 2.86, 4.78, "2", "Controlled Shifts & M1", AMBER, AMBER_TINT)

    # Card 2A: Clean Path
    draw_card(ax, 3.30, 3.68, 2.58, 0.66, ROYAL_BLUE)
    ax.text(3.46, 4.14, "Clean NFC Evaluation Path", ha="left", va="center", fontsize=8.3, fontweight="bold", color=SLATE_900, zorder=5)
    ax.text(3.46, 3.86, "Unperturbed baseline (In-Domain & Cross-Gen)", ha="left", va="center", fontsize=7.0, color=SLATE_700, zorder=5)

    # Card 2B: Orthographic Suite with Pills
    draw_card(ax, 3.30, 1.66, 2.58, 1.76, AMBER)
    ax.text(3.46, 3.22, "Vietnamese Orthographic Suite", ha="left", va="center", fontsize=8.3, fontweight="bold", color=AMBER, zorder=5)
    ax.text(3.46, 2.98, r"Deterministic per-doc seed · $p \in \{0.3, 1.0\}$",
            ha="left", va="center", fontsize=7.0, color=SLATE_700, zorder=5)
    # 5 crisp pills
    draw_pill(ax, 3.46, 2.52, 1.12, 0.30, "O1 Diacritic Drop", "#FEF3C7", AMBER)
    draw_pill(ax, 4.66, 2.52, 1.10, 0.30, "O2 Tone Noise", "#FEF3C7", AMBER)
    draw_pill(ax, 3.46, 2.13, 1.12, 0.30, "O3 Unicode NFD", "#FFE4E6", ROSE)
    draw_pill(ax, 4.66, 2.13, 1.10, 0.30, "O4 Spacing", "#FEF3C7", AMBER)
    draw_pill(ax, 3.46, 1.76, 2.30, 0.28, "O5 Controlled Teencode (30-word lexicon)", "#F1F5F9", SLATE_700)

    # Card 2C: Mitigation M1
    draw_card(ax, 3.30, 0.45, 2.58, 0.94, TEAL, facecolor="#FFFFFF")
    draw_shield_icon(ax, 3.60, 0.92, TEAL)
    ax.text(3.86, 1.18, "Mitigation M1: Canonicalize", ha="left", va="center", fontsize=8.1, fontweight="bold", color=TEAL, zorder=5)
    ax.text(3.86, 0.85, "NFC Normalize + Strip ZWSP\n+ Collapse Whitespace",
            ha="left", va="center", fontsize=7.0, color=SLATE_700, linespacing=1.22, zorder=5)
    draw_pill(ax, 3.86, 0.52, 1.88, 0.22, "100% NFD Recovery (0.0% ASR)", TEAL_TINT, TEAL, fontsize=6.6)

    draw_arrow(ax, 4.59, 1.64, 4.59, 1.42, color=TEAL, ls="--")

    # =========================================================================
    # STAGE 3: Dual-Paradigm Detectors & Tokenizer Probe
    # =========================================================================
    draw_zone(ax, 6.34, 0.25, 2.92, 4.78, "3", "Dual-Paradigm Detectors", TEAL, TEAL_TINT)

    # Card 3A: Word-Segmented BPE
    draw_card(ax, 6.48, 3.22, 2.64, 1.12, ROYAL_BLUE)
    draw_layers_icon(ax, 6.78, 3.78, ROYAL_BLUE)
    ax.text(7.04, 4.10, "Word-Segmented BPE", ha="left", va="center", fontsize=8.3, fontweight="bold", color=ROYAL_BLUE, zorder=5)
    ax.text(7.04, 3.68, "pyvi.ViTokenizer (auto-NFC)\n→ PhoBERT-base-v2 (135M)\n3 seeds · FP16 · max_len=256",
            ha="left", va="center", fontsize=7.0, color=SLATE_700, linespacing=1.24, zorder=5)

    # Card 3B: Multilingual SentencePiece
    draw_card(ax, 6.48, 1.84, 2.64, 1.14, TEAL)
    draw_layers_icon(ax, 6.78, 2.41, TEAL)
    ax.text(7.04, 2.74, "Multilingual SentencePiece", ha="left", va="center", fontsize=8.3, fontweight="bold", color=TEAL, zorder=5)
    ax.text(7.04, 2.30, "• XLM-R-base (278M)\n• mDeBERTa-v3-base (278M)\n3 seeds · FP16 · max_len=256",
            ha="left", va="center", fontsize=7.0, color=SLATE_700, linespacing=1.24, zorder=5)

    # Card 3C: Mechanistic Tokenizer Probe
    draw_card(ax, 6.48, 0.45, 2.64, 1.14, ROSE)
    ax.text(6.64, 1.38, "Tokenizer Diagnostics (RQ3)", ha="left", va="center", fontsize=8.2, fontweight="bold", color=ROSE, zorder=5)
    ax.text(6.64, 0.90, "• Fertility (tokens / syllable)\n• OOV (<unk>) & Truncation Rate\n• NFD Normalization Asymmetry\n• Cross-Gen Prediction Inversion",
            ha="left", va="center", fontsize=6.95, color=SLATE_700, linespacing=1.24, zorder=5)

    # =========================================================================
    # STAGE 4: Calibration & Statistical Audit
    # =========================================================================
    draw_zone(ax, 9.58, 0.25, 2.90, 4.78, "4", "Calibration & Audit", INDIGO, INDIGO_TINT)

    # Card 4A: Clean Val Calibration + Mini Distribution Plot
    draw_card(ax, 9.72, 3.12, 2.62, 1.22, INDIGO)
    ax.text(9.88, 4.14, "Clean Val Calibration (RQ4)", ha="left", va="center", fontsize=8.2, fontweight="bold", color=INDIGO, zorder=5)
    ax.text(9.88, 3.66, r"Frozen 1% FPR $\tau_{\mathrm{clean}}$" + "\nMitigation M2:\n" + r"$T^*=\arg\min\mathrm{NLL}$",
            ha="left", va="center", fontsize=6.9, color=SLATE_700, linespacing=1.24, zorder=5)
    draw_mini_roc(ax, 11.35, 3.24, 0.88, 0.72)

    # Card 4B: Operational Metrics
    draw_card(ax, 9.72, 1.76, 2.62, 1.12, SLATE_900)
    ax.text(9.88, 2.66, "Robustness & Drift Metrics", ha="left", va="center", fontsize=8.2, fontweight="bold", color=SLATE_900, zorder=5)
    ax.text(9.88, 2.20, "• AUROC (95% Bootstrap CI)\n• Realized TPR / FPR @ " + r"$\tau_{\mathrm{clean}}$" + "\n• Attack Success Rate (ASR)\n• ECE (15 bins, Raw vs. Temp)",
            ha="left", va="center", fontsize=6.95, color=SLATE_700, linespacing=1.22, zorder=5)

    # Card 4C: Statistical Validation
    draw_card(ax, 9.72, 0.45, 2.62, 1.06, ROYAL_BLUE)
    ax.text(9.88, 1.30, "Statistical Rigor (18 Runs)", ha="left", va="center", fontsize=8.2, fontweight="bold", color=ROYAL_BLUE, zorder=5)
    ax.text(9.88, 0.86, "• 3-Seed Mean ± Std (42, 102, 202)\n• Pooled McNemar's Test\n   (N = 3,000 paired predictions)",
            ha="left", va="center", fontsize=7.0, color=SLATE_700, linespacing=1.24, zorder=5)

    draw_arrow(ax, 11.03, 3.10, 11.03, 2.91, color=INDIGO)
    draw_arrow(ax, 11.03, 1.74, 11.03, 1.54, color=SLATE_900)

    # =========================================================================
    # INTER-STAGE FLOW ARROWS (Clean, Non-Overlapping)
    # =========================================================================
    # Stage 1 -> Stage 2
    draw_arrow(ax, 2.72, 2.72, 3.28, 3.98, color=ROYAL_BLUE, rad=-0.08)
    draw_arrow(ax, 2.72, 2.52, 3.28, 2.52, color=AMBER)

    # Stage 2 -> Stage 3
    draw_arrow(ax, 5.90, 4.00, 6.46, 3.82, color=ROYAL_BLUE)
    draw_arrow(ax, 5.90, 2.52, 6.46, 2.48, color=AMBER)
    draw_arrow(ax, 5.90, 0.92, 6.46, 1.98, color=TEAL, rad=0.06)

    # Stage 3 -> Stage 4
    draw_arrow(ax, 9.14, 3.76, 9.70, 3.76, color=ROYAL_BLUE)
    draw_arrow(ax, 9.14, 2.38, 9.70, 2.38, color=TEAL)
    draw_arrow(ax, 9.14, 1.00, 9.70, 1.00, color=ROSE, ls="--")

    # Collaborative Direct Bypass Route (cleanly routed underneath Stage 2)
    ax.plot([1.48, 1.48, 7.80, 7.80], [0.43, 0.03, 0.03, 0.22],
            color=INDIGO, linestyle="--", linewidth=1.35, zorder=6)
    draw_arrow(ax, 7.80, 0.14, 7.80, 0.25, color=INDIGO, lw=1.35)
    ax.text(4.65, -0.10,
            r"Direct Collaborative Evaluation Path: 1,000 Human–LLM docs tested at frozen $\tau_{\mathrm{clean}}$ (92–97% evasion)",
            ha="center", va="center", fontsize=7.6, style="italic", fontweight="bold", color=INDIGO)

    fig.tight_layout(pad=0.12)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig0_architecture.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[Done] Saved redesigned Springer architecture -> {FIG_DIR / 'fig0_architecture.pdf'}")


if __name__ == "__main__":
    main()
