"""Direction 1: Evaluate Pretrained RADAR and Zero-Shot Statistical Detectors on Vietnamese Shifts.

Evaluates on the exact same 1,000-doc Cross-Generator & In-Domain test splits
(plus 1,000-doc Collaborative set) using clean validation to calibrate 1% FPR threshold:
  1. TrustSafeAI/RADAR-Vicuna-7B (NeurIPS 2023 adversarial-trained RoBERTa detector)
  2. Zero-Shot Perplexity (negative mean log-likelihood) via Qwen/Qwen2.5-1.5B (FP16)
  3. Zero-Shot Fast-DetectGPT (conditional probability curvature, Bao et al. ICLR 2024)
     via Qwen/Qwen2.5-1.5B (FP16)

All model caches stay on D: drive under `<project_root>/.cache/huggingface`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache" / "huggingface"
os.environ["HF_DATASETS_CACHE"] = str(CACHE_DIR / "datasets")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "hub")
os.environ["HF_HUB_CACHE"] = str(CACHE_DIR / "hub")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from src.data.audit_and_split import read_jsonl
from src.evaluation.metrics import (
    bootstrap_ci,
    calibrate_threshold_at_fpr,
    compute_auroc,
    evaluate_at_threshold,
)
from src.transforms.orthographic import (
    apply_orthographic_transform,
    canonicalize_vietnamese,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "results" / "baselines_zeroshot_radar"


def _evaluate_scores(
    name: str,
    y_true: List[int],
    scores: List[float],
    tau_clean: float,
    clean_ai_hit_mask: List[bool] | None,
    seed: int = 42,
) -> Dict[str, Any]:
    auroc, ci_lo, ci_hi = bootstrap_ci(y_true, scores, compute_auroc, n_resamples=300, seed=seed)
    ev = evaluate_at_threshold(y_true, scores, threshold=tau_clean)

    asr = None
    if clean_ai_hit_mask is not None:
        base = sum(1 for h, y in zip(clean_ai_hit_mask, y_true) if h and y == 1)
        flipped = sum(
            1 for h, y, s in zip(clean_ai_hit_mask, y_true, scores)
            if h and y == 1 and s < tau_clean
        )
        asr = (flipped / base) if base > 0 else 0.0

    return {
        "condition": name,
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "realized_tpr_at_clean_1pct_tau": round(ev["tpr"], 4),
        "realized_fpr_at_clean_1pct_tau": round(ev["fpr"], 4),
        "asr_on_clean_detected_ai": round(asr, 4) if asr is not None else None,
    }


@torch.no_grad()
def score_radar(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: List[str],
    device: torch.device,
    batch_size: int = 16,
    max_length: int = 256,
) -> List[float]:
    """Return RADAR AI probability: in TrustSafeAI/RADAR-Vicuna-7B, label 0 = AI, label 1 = Human."""
    model.eval()
    scores: List[float] = []
    # Check label mapping from model config
    id2label = getattr(model.config, "id2label", {}) or {}
    ai_idx = 0
    for idx, lbl in id2label.items():
        if "ai" in str(lbl).lower() or "machine" in str(lbl).lower():
            ai_idx = int(idx)
            break

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(**enc).logits
        probs = F.softmax(logits.float(), dim=-1)[:, ai_idx].cpu().tolist()
        scores.extend(probs)
    return scores


@torch.no_grad()
def score_zeroshot_lm(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: List[str],
    device: torch.device,
    max_length: int = 256,
) -> Tuple[List[float], List[float]]:
    """Compute (neg_nll_score, fast_detectgpt_curvature_score) in a single forward pass.

    Higher score => more likely AI-generated.
      - neg_nll: mean log p(x_t | x_<t) (equivalent to -log(PPL); LLMs assign higher log-prob to AI text)
      - fast_detectgpt: analytical conditional probability curvature (Bao et al., ICLR 2024):
        (mean_t log p(x_t) - mean_t E_q[log p(v)]) / sqrt(mean_t Var_q[log p(v)])
        where q = p(. | x_<t) (white-box sampling-free exact expectation & variance!).
    """
    model.eval()
    ppl_scores: List[float] = []
    curv_scores: List[float] = []

    for txt in texts:
        enc = tokenizer(
            txt,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] < 4:
            ppl_scores.append(-10.0)
            curv_scores.append(0.0)
            continue

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(input_ids=input_ids).logits[:, :-1, :].float()  # [1, T-1, V]
        targets = input_ids[:, 1:]  # [1, T-1]

        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        # Observed token log-probabilities
        token_ll = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # [1, T-1]
        mean_ll = token_ll.mean().item()

        # Exact conditional expectation & variance under p(. | x_<t) (Fast-DetectGPT)
        mean_q = (probs * log_probs).sum(dim=-1)  # [1, T-1]
        var_q = (probs * (log_probs ** 2)).sum(dim=-1) - (mean_q ** 2)
        var_q = torch.clamp(var_q, min=1e-6)

        num = (token_ll - mean_q).sum().item()
        denom = torch.sqrt(var_q.sum()).item()
        curvature = num / max(denom, 1e-6)

        ppl_scores.append(float(mean_ll))
        curv_scores.append(float(curvature))

    return ppl_scores, curv_scores


def build_shift_conditions(texts: List[str], seed: int = 42) -> List[Tuple[str, List[str]]]:
    nfd_texts = [apply_orthographic_transform(t, "unicode_nfd", 1.0, seed + i) for i, t in enumerate(texts)]
    return [
        ("clean", texts),
        ("diacritic_drop_p0.3", [apply_orthographic_transform(t, "diacritic_drop", 0.3, seed + i) for i, t in enumerate(texts)]),
        ("diacritic_drop_p1.0", [apply_orthographic_transform(t, "diacritic_drop", 1.0, seed + i) for i, t in enumerate(texts)]),
        ("tone_noise_p1.0", [apply_orthographic_transform(t, "tone_noise", 1.0, seed + i) for i, t in enumerate(texts)]),
        ("teencode_p0.3", [apply_orthographic_transform(t, "teencode", 0.3, seed + i) for i, t in enumerate(texts)]),
        ("unicode_nfd_p1.0", nfd_texts),
        ("unicode_nfd_p1.0+M1_canonicalize", [canonicalize_vietnamese(t) for t in nfd_texts]),
    ]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Use pilot_indomain (all 4 LLM families in test) for zero-shot / pretrained evaluation
    recs = read_jsonl(PROCESSED_DIR / "pilot_indomain.jsonl")
    val_recs = [r for r in recs if r["split"] == "val" and r["label"] in (0, 1)]
    test_recs = [r for r in recs if r["split"] == "test" and r["label"] in (0, 1)]
    collab_recs = read_jsonl(PROCESSED_DIR / "pilot_collaborative_test.jsonl")

    val_texts = [r["text"] for r in val_recs]
    val_labels = [int(r["label"]) for r in val_recs]
    test_texts = [r["text"] for r in test_recs]
    test_labels = [int(r["label"]) for r in test_recs]
    collab_texts = [r["text"] for r in collab_recs]

    conditions = build_shift_conditions(test_texts, seed=42)
    report: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # 1. Pretrained RADAR (NeurIPS 2023)
    # -------------------------------------------------------------------------
    print("[RADAR] Loading TrustSafeAI/RADAR-Vicuna-7B...")
    radar_name = "TrustSafeAI/RADAR-Vicuna-7B"
    r_tok = AutoTokenizer.from_pretrained(radar_name, cache_dir=str(CACHE_DIR / "hub"))
    r_mod = AutoModelForSequenceClassification.from_pretrained(
        radar_name, cache_dir=str(CACHE_DIR / "hub")
    ).to(device)

    val_scores = score_radar(r_mod, r_tok, val_texts, device)
    tau_radar = calibrate_threshold_at_fpr(val_labels, val_scores, target_fpr=0.01)

    radar_rows = []
    clean_mask = None
    for cond_name, c_texts in conditions:
        sc = score_radar(r_mod, r_tok, c_texts, device)
        row = _evaluate_scores(cond_name, test_labels, sc, tau_radar, clean_mask)
        if cond_name == "clean":
            clean_mask = [y == 1 and s >= tau_radar for y, s in zip(test_labels, sc)]
        radar_rows.append(row)
        print(f"  [RADAR] {cond_name}: AUROC={row['auroc']} | TPR@1%={row['realized_tpr_at_clean_1pct_tau']} | ASR={row['asr_on_clean_detected_ai']}")

    collab_sc = score_radar(r_mod, r_tok, collab_texts, device)
    collab_flag_radar = float(np.mean([1 if s >= tau_radar else 0 for s in collab_sc]))
    report["RADAR_pretrained"] = {
        "model": radar_name,
        "clean_1pct_tau": round(tau_radar, 6),
        "collaborative_ai_flag_rate": round(collab_flag_radar, 4),
        "results": radar_rows,
    }
    del r_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 2 & 3. Zero-Shot Perplexity (-NLL) & Fast-DetectGPT
    #        Using Vietnamese GPT-2 (NlpHUST/gpt2-vietnamese, 124M) + Qwen2.5-0.5B
    # -------------------------------------------------------------------------
    out_json = OUT_DIR / "zeroshot_radar_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for tag, lm_name in [
        ("GPT2_VI", "NlpHUST/gpt2-vietnamese"),
        ("Qwen25_0.5B", "Qwen/Qwen2.5-0.5B-Instruct"),
    ]:
        print(f"[ZeroShot] Loading {lm_name} in FP16...", flush=True)
        lm_tok = AutoTokenizer.from_pretrained(lm_name, cache_dir=str(CACHE_DIR / "hub"))
        lm_mod = AutoModelForCausalLM.from_pretrained(
            lm_name,
            dtype=torch.float16 if device.type == "cuda" else torch.float32,
            cache_dir=str(CACHE_DIR / "hub"),
        ).to(device)

        val_ppl, val_curv = score_zeroshot_lm(lm_mod, lm_tok, val_texts, device)
        tau_ppl = calibrate_threshold_at_fpr(val_labels, val_ppl, target_fpr=0.01)
        tau_curv = calibrate_threshold_at_fpr(val_labels, val_curv, target_fpr=0.01)

        ppl_rows, curv_rows = [], []
        clean_mask_ppl, clean_mask_curv = None, None
        for cond_name, c_texts in conditions:
            s_ppl, s_curv = score_zeroshot_lm(lm_mod, lm_tok, c_texts, device)
            r_ppl = _evaluate_scores(cond_name, test_labels, s_ppl, tau_ppl, clean_mask_ppl)
            r_curv = _evaluate_scores(cond_name, test_labels, s_curv, tau_curv, clean_mask_curv)
            if cond_name == "clean":
                clean_mask_ppl = [y == 1 and s >= tau_ppl for y, s in zip(test_labels, s_ppl)]
                clean_mask_curv = [y == 1 and s >= tau_curv for y, s in zip(test_labels, s_curv)]
            ppl_rows.append(r_ppl)
            curv_rows.append(r_curv)
            print(
                f"  [{tag}] {cond_name}: "
                f"PPL AUROC={r_ppl['auroc']} (TPR={r_ppl['realized_tpr_at_clean_1pct_tau']}) | "
                f"FastDetectGPT AUROC={r_curv['auroc']} (TPR={r_curv['realized_tpr_at_clean_1pct_tau']})",
                flush=True,
            )

        c_ppl, c_curv = score_zeroshot_lm(lm_mod, lm_tok, collab_texts, device)
        report[f"ZeroShot_PPL_{tag}"] = {
            "model": lm_name,
            "clean_1pct_tau": round(tau_ppl, 6),
            "collaborative_ai_flag_rate": round(float(np.mean([1 if s >= tau_ppl else 0 for s in c_ppl])), 4),
            "results": ppl_rows,
        }
        report[f"FastDetectGPT_{tag}"] = {
            "model": lm_name,
            "clean_1pct_tau": round(tau_curv, 6),
            "collaborative_ai_flag_rate": round(float(np.mean([1 if s >= tau_curv else 0 for s in c_curv])), 4),
            "results": curv_rows,
        }
        report["elapsed_seconds"] = round(time.time() - t0, 1)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        del lm_mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[Done] Saved Direction 1 report -> {out_json} ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
