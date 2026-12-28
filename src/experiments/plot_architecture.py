"""Generate a clean, academic-minimalist vector architecture diagram for Springer LNNS.

Design principles:
  - Monochrome charcoal/slate palette + a single deep-navy accent (#1E3A5F)
  - Crisp thin hairlines, generous whitespace, zero drop-shadows or loud fills
  - 100% print-safe in grayscale and razor-sharp at Springer's 122mm text width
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

# Minimalist Academic Palette (Monochrome + Single Deep Navy Accent)
INK = "#111827"
SUBTLE_INK = "#4B5563"
LINE = "#374151"
MUTED_LINE = "#CBD5E1"
BG_PANEL = "#F8FAFC"
BG_SOFT = "#F1F5F9"
ACCENT = "#1E3A5F"       # Single restrained academic navy
ACCENT_BG = "#EEF2F6"


def draw_column_header(ax: plt.Axes, x: float, y: float, w: float, num: str, label: str) -> None:
    ax.text(x, y + 0.14, num, ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=ACCENT)
    ax.text(x + 0.34, y + 0.14, label, ha="left", va="bottom", fontsize=8.6, fontweight="bold", color=INK)
    ax.plot([x, x + w], [y + 0.05, y + 0.05], color=INK, linewidth=1.1)


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fill: str = "#FFFFFF",
    border: str = LINE,
    lw: float = 0.85,
    title_color: str = INK,
    ls: str = "-",
) -> None:
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=fill, edgecolor=border, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(rect)
    ax.text(
        x + 0.14, y + h - 0.22, title,
        ha="left", va="center", fontsize=8.3, fontweight="bold", color=title_color, zorder=4,
    )
    ax.text(
        x + 0.14, y + (h - 0.36) / 2 + 0.03, body,
        ha="left", va="center", fontsize=7.25, color=SUBTLE_INK, linespacing=1.28, zorder=4,
    )


def draw_arrow(
    ax: plt.Axes,
    x1: float, y1: float, x2: float, y2: float,
    color: str = LINE, lw: float = 1.0, ls: str = "-", rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.5,head_width=2.4",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=6,
    )
    ax.add_patch(arr)


def draw_mini_threshold(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> None:
    ax.plot([x0, x0 + w], [y0, y0], color=SUBTLE_INK, lw=0.65, zorder=4)
    ax.plot([x0, x0], [y0, y0 + h], color=SUBTLE_INK, lw=0.65, zorder=4)
    t = np.linspace(0, 1, 40)
    y_h = np.exp(-((t - 0.26) / 0.13) ** 2) * h * 0.84
    y_a = np.exp(-((t - 0.74) / 0.13) ** 2) * h * 0.84
    ax.fill_between(x0 + t * w, y0, y0 + y_h, color=SUBTLE_INK, alpha=0.14, zorder=4)
    ax.fill_between(x0 + t * w, y0, y0 + y_a, color=ACCENT, alpha=0.22, zorder=4)
    ax.plot(x0 + t * w, y0 + y_h, color=SUBTLE_INK, lw=0.85, zorder=5)
    ax.plot(x0 + t * w, y0 + y_a, color=ACCENT, lw=0.95, zorder=5)
    tx = x0 + 0.56 * w
    ax.plot([tx, tx], [y0, y0 + h * 0.94], color=INK, lw=0.95, ls="--", zorder=6)
    ax.text(tx + 0.03, y0 + h * 0.86, r"$\tau_{1\%}$", fontsize=6.8, color=INK, zorder=6)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(-0.22, 4.78)
    ax.axis("off")

    # Subtle vertical dashed dividers between the 4 stages
    for vx in (2.94, 6.02, 9.10):
        ax.plot([vx, vx], [0.28, 4.60], color=MUTED_LINE, linewidth=0.8, linestyle=":", zorder=1)

    # =========================================================================
    # STAGE 01: DATA CURATION
    # =========================================================================
    draw_column_header(ax, 0.14, 4.30, 2.60, "01", "DATA CURATION")

    draw_box(
        ax, 0.14, 3.24, 2.60, 0.92,
        "FAIDSet-VI Corpus Audit",
        "46,542 raw → 38,562 clean VI docs\n40–600 syllables · SHA-256 dedup\n0% source-group leakage",
        fill=BG_PANEL,
    )
    draw_box(
        ax, 0.14, 1.82, 2.60, 1.14,
        "Leak-Free Pilot Splits",
        "• In-Domain (5k): 4 LLM families\n• Cross-Gen (5k): Train GPT+Llama\n   → Unseen Gemini+DeepSeek",
        fill="#FFFFFF",
    )
    draw_box(
        ax, 0.14, 0.42, 2.60, 1.12,
        "Collaborative Shift Set",
        "1,000 official test documents\nHuman–LLM co-authored text\n(GPT, Llama, Gemini, DeepSeek)",
        fill=BG_PANEL, ls="--",
    )
    draw_arrow(ax, 1.44, 3.24, 1.44, 2.98)

    # =========================================================================
    # STAGE 02: PERTURBATION & M1
    # =========================================================================
    draw_column_header(ax, 3.16, 4.30, 2.64, "02", "SHIFTS & MITIGATION")

    draw_box(
        ax, 3.16, 3.44, 2.64, 0.72,
        "Clean Evaluation Path",
        "Unperturbed NFC test splits\n(In-Domain & Cross-Generator)",
        fill="#FFFFFF",
    )
    draw_box(
        ax, 3.16, 1.62, 2.64, 1.56,
        "Orthographic Suite (O1–O5)",
        r"Deterministic seed · $p \in \{0.3, 1.0\}$" + "\n"
        "O1 Diacritic Drop   · O2 Tone Noise\n"
        "O3 Unicode NFD     · O4 Spacing\n"
        "O5 Controlled Teencode (30 words)",
        fill="#FFFFFF",
    )
    draw_box(
        ax, 3.16, 0.42, 2.64, 0.94,
        "Mitigation M1: Canonicalize",
        "Unicode NFC + Strip ZWSP\n+ Collapse Whitespace\n→ 100% NFD recovery (0.0% ASR)",
        fill=ACCENT_BG, border=ACCENT, lw=1.0, title_color=ACCENT,
    )
    draw_arrow(ax, 4.48, 1.62, 4.48, 1.38, color=ACCENT, ls="--")

    # =========================================================================
    # STAGE 03: DETECTOR ENCODERS
    # =========================================================================
    draw_column_header(ax, 6.24, 4.30, 2.64, "03", "DETECTOR ENCODERS")

    draw_box(
        ax, 6.24, 3.06, 2.64, 1.10,
        "Word-Segmented BPE",
        "pyvi.ViTokenizer (internal NFC)\n→ PhoBERT-base-v2 (135M)\n3 seeds · FP16 · max_len=256",
        fill="#FFFFFF", border=ACCENT, lw=1.0, title_color=ACCENT,
    )
    draw_box(
        ax, 6.24, 1.74, 2.64, 1.10,
        "Multilingual SentencePiece",
        "• XLM-R-base (278M)\n• mDeBERTa-v3-base (278M)\n3 seeds · FP16 · max_len=256",
        fill="#FFFFFF",
    )
    draw_box(
        ax, 6.24, 0.42, 2.64, 1.08,
        "Tokenizer Diagnostics (RQ3)",
        "• Fertility (tokens / syllable)\n• OOV (<unk>) & Truncation %\n• NFD Normalization Asymmetry",
        fill=BG_PANEL,
    )

    # =========================================================================
    # STAGE 04: CALIBRATION & AUDIT
    # =========================================================================
    draw_column_header(ax, 9.32, 4.30, 2.74, "04", "CALIBRATION & AUDIT")

    # Calibration box with embedded minimalist threshold plot
    draw_box(
        ax, 9.32, 3.02, 2.74, 1.14,
        "Clean Val Calibration (RQ4)",
        r"Frozen 1% FPR $\tau_{\mathrm{clean}}$" + "\nMitigation M2:\n" + r"$T^* = \arg\min\mathrm{NLL}$",
        fill=ACCENT_BG, border=ACCENT, lw=1.0, title_color=ACCENT,
    )
    draw_mini_threshold(ax, 11.12, 3.14, 0.82, 0.68)

    draw_box(
        ax, 9.32, 1.70, 2.74, 1.08,
        "Operational Audit Metrics",
        "• AUROC (95% Bootstrap CI)\n• Realized TPR / FPR @ " + r"$\tau_{\mathrm{clean}}$" + "\n• ASR & ECE (15 bins)",
        fill="#FFFFFF",
    )
    draw_box(
        ax, 9.32, 0.42, 2.74, 1.04,
        "Statistical Validation",
        "• 3-Seed Mean ± Std (18 runs)\n• Pooled McNemar's Test\n   (N = 3,000 paired predictions)",
        fill=BG_PANEL,
    )
    draw_arrow(ax, 10.69, 3.02, 10.69, 2.80, color=ACCENT)
    draw_arrow(ax, 10.69, 1.70, 10.69, 1.48, color=LINE)

    # =========================================================================
    # INTER-STAGE FLOW ARROWS
    # =========================================================================
    # Stage 1 -> Stage 2
    draw_arrow(ax, 2.74, 2.55, 3.14, 3.76, rad=-0.06)
    draw_arrow(ax, 2.74, 2.38, 3.14, 2.38)

    # Stage 2 -> Stage 3
    draw_arrow(ax, 5.80, 3.78, 6.22, 3.64)
    draw_arrow(ax, 5.80, 2.38, 6.22, 2.32)
    draw_arrow(ax, 5.80, 0.89, 6.22, 1.96, color=ACCENT, rad=0.05)

    # Stage 3 -> Stage 4
    draw_arrow(ax, 8.88, 3.60, 9.30, 3.60, color=ACCENT)
    draw_arrow(ax, 8.88, 2.28, 9.30, 2.28)
    draw_arrow(ax, 8.88, 0.96, 9.30, 0.96, ls="--")

    # Collaborative direct evaluation route cleanly underneath Stage 2
    ax.plot([1.44, 1.44, 7.56, 7.56], [0.42, 0.04, 0.04, 0.34],
            color=SUBTLE_INK, linestyle="--", linewidth=0.95, zorder=5)
    draw_arrow(ax, 7.56, 0.24, 7.56, 0.40, color=SUBTLE_INK, lw=0.95)
    ax.text(4.50, -0.10,
            r"Direct Collaborative Evaluation Path: 1,000 Human–LLM docs audited at frozen $\tau_{\mathrm{clean}}$ (92–97% evasion)",
            ha="center", va="center", fontsize=7.4, style="italic", color=SUBTLE_INK)

    fig.tight_layout(pad=0.10)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig0_architecture.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[Done] Saved minimalist architecture -> {FIG_DIR / 'fig0_architecture.pdf'}")


if __name__ == "__main__":
    main()
