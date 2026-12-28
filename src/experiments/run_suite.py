"""Batch runner for the full VietRobust-AIGC Q1/Q2 experiment matrix.

Runs In-Domain and Cross-Generator Holdout across:
  - vinai/phobert-base-v2   (Word-Segmented BPE)
  - xlm-roberta-base        (Multilingual SentencePiece)
  - microsoft/mdeberta-v3-base (Disentangled SentencePiece)
across multiple random seeds and aggregates results into a publication-ready
Markdown table under ``results/summary_table.md``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

MODELS = [
    ("phobert_v2", "vinai/phobert-base-v2"),
    ("xlmr_base", "xlm-roberta-base"),
    ("mdeberta_v3", "microsoft/mdeberta-v3-base"),
]

MANIFESTS = [
    ("indomain", PROCESSED_DIR / "pilot_indomain.jsonl"),
    ("cross_gen", PROCESSED_DIR / "pilot_cross_gen.jsonl"),
]


def aggregate_results() -> Path:
    grouped: Dict[tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)

    for summary_file in sorted(RESULTS_DIR.rglob("audit_summary.json")):
        parts = summary_file.relative_to(RESULTS_DIR).parts
        if len(parts) < 3 or parts[0].startswith("_"):
            continue
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        split_tag, model_tag = parts[0], parts[1]
        for row in data.get("audit_results", []):
            grouped[(split_tag, model_tag, row["condition"])].append(row)

    lines = [
        "# VietRobust-AIGC — Aggregated Audit Results (Mean ± Std across Seeds)",
        "",
        "| Setting | Model | Condition | AUROC | TPR@1%CleanTau | Realized FPR | ECE (Raw → Temp) | ASR | Fertility (tok/syl) |",
        "|---|---|---|---:|---:|---:|---|---:|---:|",
    ]

    for (split_tag, model_tag, cond), rows in sorted(grouped.items()):
        def fmt(key: str) -> str:
            vals = [r[key] for r in rows if r.get(key) is not None]
            if not vals:
                return "-"
            if len(vals) == 1:
                return f"{vals[0]:.4f}"
            return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"

        ece_raw = fmt("ece_raw")
        ece_cal = fmt("ece_temp_scaled")
        fert_vals = [r["tokenizer_diagnostics"]["mean_fertility_tok_per_syl"] for r in rows]
        fert_str = f"{np.mean(fert_vals):.3f}"

        lines.append(
            f"| {split_tag} | {model_tag} | `{cond}` | {fmt('auroc')} | "
            f"{fmt('realized_tpr_at_clean_1pct_tau')} | {fmt('realized_fpr_at_clean_1pct_tau')} | "
            f"{ece_raw} → {ece_cal} | {fmt('asr_on_clean_detected_ai')} | {fert_str} |"
        )

    out_path = RESULTS_DIR / "summary_table.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Run full VietRobust-AIGC benchmark suite")
    p.add_argument("--seeds", type=str, default="42,102,202")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--intensities", type=str, default="0.3,1.0")
    p.add_argument("--aggregate_only", action="store_true")
    args = p.parse_args()

    if not args.aggregate_only:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        for split_tag, manifest_path in MANIFESTS:
            for model_tag, model_name in MODELS:
                for seed in seeds:
                    run_dir = RESULTS_DIR / split_tag / model_tag / f"seed_{seed}"
                    if (run_dir / "audit_summary.json").exists():
                        print(f"[Skip] Already completed: {run_dir}")
                        continue
                    cmd = [
                        sys.executable,
                        "-m",
                        "src.experiments.train_and_audit",
                        "--manifest",
                        str(manifest_path),
                        "--model_name",
                        model_name,
                        "--output_dir",
                        str(run_dir),
                        "--epochs",
                        str(args.epochs),
                        "--seed",
                        str(seed),
                        "--intensities",
                        args.intensities,
                    ]
                    print(f"[Run] {' '.join(cmd)}")
                    subprocess.run(cmd, check=True)

    table_path = aggregate_results()
    print(f"[Aggregated] Summary table written -> {table_path}")


if __name__ == "__main__":
    main()
