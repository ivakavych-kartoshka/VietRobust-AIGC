"""Evaluate all 18 trained checkpoints on Human-LLM Collaborative Shift & run McNemar tests.

Runs 100% offline using cached Hugging Face models on D: drive and existing
``best_model.pt`` checkpoints from the 3-seed benchmark suite.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache" / "huggingface"
os.environ["HF_DATASETS_CACHE"] = str(CACHE_DIR / "datasets")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "hub")
os.environ["HF_HUB_CACHE"] = str(CACHE_DIR / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.audit_and_split import read_jsonl
from src.evaluation.calibration_and_tokenizer import (
    apply_temperature_binary,
    preprocess_for_phobert,
)
from src.evaluation.metrics import mcnemar_test
from src.experiments.train_and_audit import predict_logits

RESULTS_DIR = PROJECT_ROOT / "results"
COLLAB_MANIFEST = PROJECT_ROOT / "data" / "processed" / "pilot_collaborative_test.jsonl"

MODEL_MAP = {
    "phobert_v2": "vinai/phobert-base-v2",
    "xlmr_base": "xlm-roberta-base",
    "mdeberta_v3": "microsoft/mdeberta-v3-base",
}
SETTINGS = ["indomain", "cross_gen"]
SEEDS = [42, 102, 202]
GENERATORS = ["gpt", "llama", "gemini", "deepseek"]


def eval_collaborative() -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    collab_recs = read_jsonl(COLLAB_MANIFEST)
    texts = [r["text"] for r in collab_recs]
    dummy_labels = [1] * len(texts)
    gens = [str(r.get("generator", "unknown")).lower() for r in collab_recs]

    per_run_results: Dict[str, Any] = {}
    grouped_overall: Dict[tuple[str, str], List[float]] = defaultdict(list)
    grouped_by_gen: Dict[tuple[str, str, str], List[float]] = defaultdict(list)

    for model_tag, model_name in MODEL_MAP.items():
        use_phobert = "phobert" in model_name.lower()
        preprocessor = preprocess_for_phobert if use_phobert else None
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(CACHE_DIR / "hub"))

        for setting in SETTINGS:
            for seed in SEEDS:
                run_dir = RESULTS_DIR / setting / model_tag / f"seed_{seed}"
                ckpt_path = run_dir / "best_model.pt"
                summary_path = run_dir / "audit_summary.json"
                if not ckpt_path.exists() or not summary_path.exists():
                    continue

                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                tau_clean = float(summary["clean_1pct_fpr_threshold_raw"])

                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name, num_labels=2, cache_dir=str(CACHE_DIR / "hub")
                ).to(device)
                model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

                logits = predict_logits(
                    model, texts, dummy_labels, tokenizer, 256, 32, device, preprocessor
                )
                probs = apply_temperature_binary(logits, temperature=1.0)
                preds = [1 if p >= tau_clean else 0 for p in probs]

                overall_rate = float(np.mean(preds))
                mean_prob = float(np.mean(probs))
                by_gen_rates: Dict[str, float] = {}
                for g in GENERATORS:
                    g_preds = [pr for pr, gn in zip(preds, gens) if gn == g]
                    rate = float(np.mean(g_preds)) if g_preds else 0.0
                    by_gen_rates[g] = round(rate, 4)
                    grouped_by_gen[(setting, model_tag, g)].append(rate)

                grouped_overall[(setting, model_tag)].append(overall_rate)
                key = f"{setting}/{model_tag}/seed_{seed}"
                per_run_results[key] = {
                    "clean_1pct_tau": tau_clean,
                    "overall_ai_detection_rate": round(overall_rate, 4),
                    "mean_ai_prob": round(mean_prob, 4),
                    "by_generator": by_gen_rates,
                }
                print(f"[Collab] {key}: detect_rate={overall_rate:.4f} | by_gen={by_gen_rates}")
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    aggregated: Dict[str, Any] = {}
    for setting in SETTINGS:
        aggregated[setting] = {}
        for model_tag in MODEL_MAP:
            vals = grouped_overall[(setting, model_tag)]
            gen_agg = {}
            for g in GENERATORS:
                gvals = grouped_by_gen[(setting, model_tag, g)]
                gen_agg[g] = {
                    "mean": round(float(np.mean(gvals)), 4),
                    "std": round(float(np.std(gvals)), 4),
                }
            aggregated[setting][model_tag] = {
                "overall_mean": round(float(np.mean(vals)), 4),
                "overall_std": round(float(np.std(vals)), 4),
                "by_generator": gen_agg,
            }

    return {"per_run": per_run_results, "aggregated": aggregated}


def run_mcnemar_comparisons() -> List[Dict[str, Any]]:
    pairs = [
        ("phobert_v2", "xlmr_base"),
        ("phobert_v2", "mdeberta_v3"),
        ("xlmr_base", "mdeberta_v3"),
    ]
    rows: List[Dict[str, Any]] = []

    for setting in SETTINGS:
        for m_a, m_b in pairs:
            y_all: List[int] = []
            pa_all: List[int] = []
            pb_all: List[int] = []
            for seed in SEEDS:
                fa = RESULTS_DIR / setting / m_a / f"seed_{seed}" / "predictions_clean.jsonl"
                fb = RESULTS_DIR / setting / m_b / f"seed_{seed}" / "predictions_clean.jsonl"
                if not fa.exists() or not fb.exists():
                    continue
                ra = read_jsonl(fa)
                rb = read_jsonl(fb)
                assert [x["doc_id"] for x in ra] == [x["doc_id"] for x in rb]
                y_all.extend(int(x["label"]) for x in ra)
                pa_all.extend(int(x["pred_at_1pct_fpr"]) for x in ra)
                pb_all.extend(int(x["pred_at_1pct_fpr"]) for x in rb)

            res = mcnemar_test(y_all, pa_all, pb_all)
            rows.append(
                {
                    "setting": setting,
                    "model_a": m_a,
                    "model_b": m_b,
                    "n_paired_preds": len(y_all),
                    "a_correct_b_wrong": int(res["b"]),
                    "a_wrong_b_correct": int(res["c"]),
                    "chi2": round(res["chi2"], 4),
                    "p_value": round(res["p_value"], 6),
                    "significant_005": bool(res["p_value"] < 0.05),
                }
            )
    return rows


def write_markdown(collab: Dict[str, Any], mcnemar_rows: List[Dict[str, Any]]) -> Path:
    lines = [
        "# Phase 3 Audit: Human–LLM Collaborative Shift & McNemar Significance Tests",
        "",
        "## 1. Human–LLM Collaborative Detection Rate @ Clean 1% FPR Threshold (Mean ± Std across 3 Seeds)",
        "",
        "| Setting | Model | Overall AI-Flag Rate | GPT | Llama | Gemini | DeepSeek |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for setting in SETTINGS:
        for model_tag in MODEL_MAP:
            entry = collab["aggregated"][setting][model_tag]
            overall = f"{entry['overall_mean']:.4f} ± {entry['overall_std']:.4f}"
            g_cells = [
                f"{entry['by_generator'][g]['mean']:.4f} ± {entry['by_generator'][g]['std']:.4f}"
                for g in GENERATORS
            ]
            lines.append(f"| {setting} | `{model_tag}` | {overall} | " + " | ".join(g_cells) + " |")

    lines.extend(
        [
            "",
            "## 2. Paired McNemar's Tests on Clean Predictions @ 1% FPR Threshold (Pooled across 3 Seeds, N=3,000)",
            "",
            "| Setting | Model A | Model B | A✓ B✗ | A✗ B✓ | $\\chi^2$ | p-value | Significant ($p < 0.05$) |",
            "|---|---|---|---:|---:|---:|---:|:---:|",
        ]
    )
    for r in mcnemar_rows:
        sig = "Yes" if r["significant_005"] else "No"
        lines.append(
            f"| {r['setting']} | `{r['model_a']}` | `{r['model_b']}` | "
            f"{r['a_correct_b_wrong']} | {r['a_wrong_b_correct']} | {r['chi2']:.4f} | {r['p_value']:.6f} | {sig} |"
        )

    out_md = RESULTS_DIR / "collaborative_and_mcnemar.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main() -> None:
    collab = eval_collaborative()
    mcnemar_rows = run_mcnemar_comparisons()

    out_json = RESULTS_DIR / "collaborative_and_mcnemar_report.json"
    out_json.write_text(
        json.dumps({"collaborative": collab, "mcnemar": mcnemar_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    out_md = write_markdown(collab, mcnemar_rows)
    print(f"[Done] Saved JSON -> {out_json}")
    print(f"[Done] Saved Markdown -> {out_md}")


if __name__ == "__main__":
    main()
