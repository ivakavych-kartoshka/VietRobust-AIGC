"""Generate VietRobust-AIGC architecture diagram in clean systems-paper style.

Visual grammar:
  - Large, highly legible serif typography (bold titles + concise 1-line subtitles)
  - Dashed outer boundary containers with top captions
  - Four semantic box styles:
      * Soft Blue   : Clean data / reference model / calibrated gate
      * Hatched Orange : Perturbed / shifted inputs (O1–O5 & Collaborative)
      * Double-Border Green : Mitigation, probing, and audit mechanisms
      * Soft Gray   : Multilingual encoders under evaluation
  - Three arrow encodings with bottom legend:
      * Solid blue   : clean / model
      * Dashed orange: perturbed / shift
      * Double green : mitigation / audit
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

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

# Restrained Systems-Paper Palette (matching reference style)
BLUE_BG = "#E8F2FC"
BLUE_BD = "#2B5E8E"

GREEN_BG = "#E7F5EC"
GREEN_BD = "#2D6A4F"

ORANGE_BG = "#FFF8F3"
ORANGE_BD = "#B8561A"
ORANGE_HATCH = "#F1C4A4"

GRAY_BG = "#EEF1F4"
GRAY_BD = "#64748B"

BOUNDARY_BD = "#94A3B8"
BOUNDARY_TXT = "#526071"
TEXT_DARK = "#0F172A"
TEXT_SUB = "#334155"


def draw_boundary(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str) -> None:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor="none", edgecolor=BOUNDARY_BD, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h + 0.14, title,
        ha="center", va="bottom", fontsize=12.0, fontweight="bold", color=BOUNDARY_TXT, zorder=3,
    )


def draw_node(
    ax: plt.Axes,
    x: float, y: float, w: float, h: float,
    title: str, subtitle: str,
    style: str = "blue",
    icon: str | None = None,
    title_y_ratio: float = 0.56,
    sub_y_ratio: float = 0.22,
) -> None:
    if style == "blue":
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor=BLUE_BG, edgecolor=BLUE_BD, linewidth=1.25, zorder=3,
        )
        ax.add_patch(p)
    elif style == "gray":
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor=GRAY_BG, edgecolor=GRAY_BD, linewidth=1.25, zorder=3,
        )
        ax.add_patch(p)
    elif style == "orange_hatch":
        # Base fill + subtle diagonal hatch + crisp outer border
        bg = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor=ORANGE_BG, edgecolor=ORANGE_HATCH, linewidth=0.5, hatch="////", zorder=3,
        )
        ax.add_patch(bg)
        bd = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor="none", edgecolor=ORANGE_BD, linewidth=1.35, zorder=4,
        )
        ax.add_patch(bd)
    elif style == "double_green":
        outer = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.11",
            facecolor=GREEN_BG, edgecolor=GREEN_BD, linewidth=1.25, zorder=3,
        )
        inner = FancyBboxPatch(
            (x + 0.045, y + 0.045), w - 0.09, h - 0.09,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor="none", edgecolor=GREEN_BD, linewidth=0.85, zorder=4,
        )
        ax.add_patch(outer)
        ax.add_patch(inner)

    # Optional crisp line-art icon
    if icon == "db":
        cx, cy = x + w / 2, y + h * 0.80
        ax.add_patch(Rectangle((cx - 0.16, cy - 0.10), 0.32, 0.20, facecolor=BLUE_BG, edgecolor=BLUE_BD, lw=1.1, zorder=5))
        ax.add_patch(Ellipse((cx, cy + 0.10), 0.32, 0.09, facecolor=BLUE_BG, edgecolor=BLUE_BD, lw=1.1, zorder=6))
        ax.add_patch(Ellipse((cx, cy - 0.10), 0.32, 0.09, facecolor=BLUE_BG, edgecolor=BLUE_BD, lw=1.1, zorder=4))
        ax.plot([cx - 0.16, cx + 0.16], [cy, cy], color=BLUE_BD, lw=0.9, zorder=6)
    elif icon == "wave":
        cx, cy = x + w / 2, y + h * 0.80
        ax.plot([cx - 0.22, cx - 0.06, cx + 0.06, cx + 0.22],
                [cy - 0.08, cy + 0.09, cy + 0.09, cy - 0.08],
                color=BLUE_BD, lw=1.5, solid_capstyle="round", zorder=5)
    elif icon == "alert":
        cx, cy = x + w / 2, y + h * 0.80
        ax.add_patch(FancyBboxPatch((cx - 0.18, cy - 0.10), 0.36, 0.20,
                                    boxstyle="round,pad=0.0,rounding_size=0.03",
                                    facecolor="white", edgecolor=ORANGE_BD, lw=1.15, zorder=5))
        ax.plot([cx - 0.17, cx, cx + 0.17], [cy + 0.08, cy - 0.02, cy + 0.08],
                color=ORANGE_BD, lw=1.1, zorder=6)
    elif icon == "graph":
        cx, cy = x + 1.15, y + h * 0.68
        pts = [(cx - 0.18, cy + 0.10), (cx + 0.18, cy + 0.10), (cx, cy - 0.14)]
        ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color=GREEN_BD, lw=1.2, zorder=5)
        ax.plot([pts[0][0], pts[2][0]], [pts[0][1], pts[2][1]], color=GREEN_BD, lw=1.2, zorder=5)
        ax.plot([pts[1][0], pts[2][0]], [pts[1][1], pts[2][1]], color=GREEN_BD, lw=1.2, zorder=5)
        for px, py in pts:
            ax.add_patch(Circle((px, py), 0.08, facecolor=GREEN_BG, edgecolor=GREEN_BD, lw=1.2, zorder=6))

    tx = x + w / 2
    ax.text(
        tx, y + h * title_y_ratio, title,
        ha="center", va="center", fontsize=11.4, fontweight="bold", color=TEXT_DARK, linespacing=1.18, zorder=6,
    )
    ax.text(
        tx, y + h * sub_y_ratio, subtitle,
        ha="center", va="center", fontsize=9.2, color=TEXT_SUB, zorder=6,
    )


def draw_single_arrow(ax: plt.Axes, pts: list[tuple[float, float]], color: str, ls: str = "-") -> None:
    if len(pts) > 2:
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, lw=1.55, linestyle=ls, solid_joinstyle="round", zorder=5)
    p1, p2 = pts[-2], pts[-1]
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color=color, linewidth=1.55, linestyle=ls, zorder=6,
    )
    ax.add_patch(arr)


def draw_double_green_arrow(ax: plt.Axes, pts: list[tuple[float, float]]) -> None:
    """Draw a clean double-line green arrow (policy / mitigation / audit style)."""
    xs, ys = zip(*pts)
    # Outer thick green stroke + inner white core creates crisp double line
    ax.plot(xs[:-1], ys[:-1], color=GREEN_BD, lw=3.6, solid_joinstyle="miter", zorder=5)
    ax.plot(xs[:-1], ys[:-1], color="white", lw=1.3, solid_joinstyle="miter", zorder=5.2)

    p1, p2 = pts[-2], pts[-1]
    # Shorten inner white slightly before arrowhead
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = max(1e-6, (dx * dx + dy * dy) ** 0.5)
    shrink = min(0.16, dist * 0.4)
    p_mid = (p2[0] - dx / dist * shrink, p2[1] - dy / dist * shrink)

    ax.plot([p1[0], p_mid[0]], [p1[1], p_mid[1]], color=GREEN_BD, lw=3.6, zorder=5)
    ax.plot([p1[0], p_mid[0]], [p1[1], p_mid[1]], color="white", lw=1.3, zorder=5.2)

    arr = FancyArrowPatch(
        p_mid, p2,
        arrowstyle="-|>,head_length=6.5,head_width=4.2",
        color=GREEN_BD, linewidth=1.6, zorder=6,
    )
    ax.add_patch(arr)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.2, 5.75))
    ax.set_xlim(0.0, 13.2)
    ax.set_ylim(-0.55, 5.20)
    ax.axis("off")

    # =========================================================================
    # OUTER DASHED BOUNDARIES
    # =========================================================================
    draw_boundary(ax, 0.20, 0.65, 2.35, 3.95, "Data Ingestion")
    draw_boundary(ax, 2.88, 0.25, 10.12, 4.35, "VietRobust-AIGC Audit Boundary")

    # =========================================================================
    # LEFT BOUNDARY: DATA INGESTION
    # =========================================================================
    draw_node(
        ax, 0.42, 3.12, 1.90, 1.24,
        "Clean Corpus", "FAIDSet-VI (38.6k)",
        style="blue", icon="wave", title_y_ratio=0.48, sub_y_ratio=0.18,
    )
    draw_node(
        ax, 0.42, 0.90, 1.90, 1.24,
        "Shift Inputs", "O1–O5 & Collab.",
        style="orange_hatch", icon="alert", title_y_ratio=0.48, sub_y_ratio=0.18,
    )

    # =========================================================================
    # RIGHT BOUNDARY: AUDIT PIPELINE
    # =========================================================================
    # Col 1: M1 Canonicalizer
    draw_node(
        ax, 3.14, 2.02, 2.00, 1.18,
        "M1\nCanonicalizer", "Optional NFC & space",
        style="double_green", title_y_ratio=0.60, sub_y_ratio=0.19,
    )

    # Col 2: Tokenizer Probe
    draw_node(
        ax, 5.56, 2.02, 2.00, 1.18,
        "Tokenizer\nProbe", "Fertility & NFD",
        style="double_green", title_y_ratio=0.60, sub_y_ratio=0.19,
    )

    # Col 3 Top: Word-BPE (PhoBERT-v2)
    draw_node(
        ax, 8.28, 3.14, 2.05, 1.22,
        "PhoBERT-v2", "Word-BPE (pyvi)",
        style="blue", icon="db", title_y_ratio=0.48, sub_y_ratio=0.18,
    )

    # Col 3 Bottom: SentencePiece Encoders
    draw_node(
        ax, 8.28, 1.56, 2.05, 1.10,
        "SentencePiece\nEncoders", "XLM-R & mDeBERTa",
        style="gray", title_y_ratio=0.58, sub_y_ratio=0.19,
    )

    # Col 4 Top: 1% FPR Gate
    draw_node(
        ax, 10.92, 3.22, 1.88, 1.12,
        "1% FPR\nCalibration", r"Frozen $\tau_{\mathrm{clean}}$ & M2",
        style="blue", title_y_ratio=0.60, sub_y_ratio=0.19,
    )

    # Col 4 Bottom: Robustness Audit
    draw_node(
        ax, 10.92, 1.56, 1.88, 1.10,
        "Audit &\nScoring", "AUROC, TPR, ASR",
        style="double_green", title_y_ratio=0.58, sub_y_ratio=0.19,
    )

    # Bottom Wide Box: Statistical Validation Store
    draw_node(
        ax, 6.72, 0.42, 4.92, 0.90,
        "Statistical Validation Store",
        "3-Seed Mean ± Std (18 runs) & Pooled McNemar (N = 3,000)",
        style="double_green", icon="graph", title_y_ratio=0.60, sub_y_ratio=0.22,
    )

    # =========================================================================
    # ROUTED ARROWS & LABELS
    # =========================================================================
    # Clean Corpus -> M1 Canonicalizer (blue orthogonal)
    draw_single_arrow(ax, [(2.34, 3.74), (4.14, 3.74), (4.14, 3.23)], BLUE_BD)

    # Shift Inputs -> M1 Canonicalizer (dashed orange orthogonal)
    draw_single_arrow(ax, [(2.34, 1.52), (4.14, 1.52), (4.14, 1.99)], ORANGE_BD, ls=(0, (4, 3)))

    # M1 Canonicalizer -> Tokenizer Probe
    draw_single_arrow(ax, [(5.16, 2.61), (5.53, 2.61)], BLUE_BD)

    # Tokenizer Probe -> Fork to PhoBERT-v2 and SentencePiece
    draw_single_arrow(ax, [(7.58, 2.61), (7.92, 2.61)], BLUE_BD)
    draw_single_arrow(ax, [(7.92, 2.61), (7.92, 3.75), (8.25, 3.75)], BLUE_BD)
    draw_single_arrow(ax, [(7.92, 2.61), (7.92, 2.11), (8.25, 2.11)], BLUE_BD)

    # PhoBERT-v2 & SentencePiece BOTH feed parallel logits -> Calibration & Audit
    draw_single_arrow(ax, [(10.35, 3.75), (10.89, 3.75)], BLUE_BD)
    ax.text(10.62, 3.92, "logits", ha="center", va="bottom", fontsize=8.8, color=TEXT_SUB)
    draw_single_arrow(ax, [(10.35, 2.11), (10.89, 2.11)], BLUE_BD)
    ax.text(10.62, 2.27, "logits", ha="center", va="bottom", fontsize=8.8, color=TEXT_SUB)
    # Cross-merge PhoBERT-v2 -> Audit & Scoring cleanly via vertical bus at x=10.62
    ax.plot([10.62, 10.62], [3.75, 2.11], color=BLUE_BD, lw=1.45, zorder=5)

    # 1% FPR Calibration -> Audit & Scoring (apply frozen threshold, double green)
    draw_double_green_arrow(ax, [(11.86, 3.20), (11.86, 2.69)])
    ax.text(11.98, 2.94, r"apply $\tau$", ha="left", va="center", fontsize=9.2, color=TEXT_SUB)

    # Tokenizer Probe -> Statistical Validation Store (double green)
    draw_double_green_arrow(ax, [(6.18, 2.00), (6.18, 0.87), (6.70, 0.87)])
    ax.text(6.05, 1.44, "fertility", ha="right", va="center", fontsize=9.2, color=TEXT_SUB)

    # Audit & Scoring -> Statistical Validation Store (double green)
    draw_double_green_arrow(ax, [(11.86, 1.54), (11.86, 0.87), (11.66, 0.87)])
    ax.text(11.98, 1.22, "audit", ha="left", va="center", fontsize=9.2, color=TEXT_SUB)

    # =========================================================================
    # BOTTOM LEGEND
    # =========================================================================
    ly = -0.22
    draw_single_arrow(ax, [(3.45, ly), (4.25, ly)], BLUE_BD)
    ax.text(4.40, ly, "clean / model", ha="left", va="center", fontsize=10.4, color=TEXT_DARK)

    draw_single_arrow(ax, [(6.15, ly), (6.95, ly)], ORANGE_BD, ls=(0, (4, 3)))
    ax.text(7.10, ly, "perturbed / shift", ha="left", va="center", fontsize=10.4, color=TEXT_DARK)

    draw_double_green_arrow(ax, [(9.15, ly), (9.95, ly)])
    ax.text(10.10, ly, "mitigation / audit", ha="left", va="center", fontsize=10.4, color=TEXT_DARK)

    fig.tight_layout(pad=0.10)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig0_architecture.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[Done] Saved reference-style architecture -> {FIG_DIR / 'fig0_architecture.pdf'}")


if __name__ == "__main__":
    main()
