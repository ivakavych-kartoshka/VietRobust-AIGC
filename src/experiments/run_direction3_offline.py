"""Direction 3 (100% Offline from D: cache):
  Part A: Context-Length Ablation (max_len=512) for XLM-R & mDeBERTa-v3 on Cross-Generator
  Part B: Zero-Shot Statistical Baseline (MLM Pseudo-Log-Likelihood via PhoBERT-v2)
  Part C: Cross-Lingual (VI -> EN FAIDSet) & Cross-Length (Short vs Long VI) OOD Audit
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import time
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
import torch.nn.functional as F
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from src.data.audit_and_split import read_jsonl, syllable_count
from src.evaluation.calibration_and_tokenizer import (
    apply_temperature_binary,
    preprocess_for_phobert,
)
from src.evaluation.metrics import (
    calibrate_threshold_at_fpr,
    compute_auroc,
    evaluate_at_threshold,
)
from src.experiments.train_and_audit import predict_logits
from src.transforms.orthographic import (
    apply_orthographic_transform,
    canonicalize_vietnamese,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FAID_RAW = PROJECT_ROOT / "data" / "raw" / "FAIDSet"
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = RESULTS_DIR / "direction3_offline"

VI_RE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]")


def run_ablation_512() -> Dict[str, Any]:
    manifest = PROCESSED_DIR / "pilot_cross_gen.jsonl"
    summary: Dict[str, Any] = {}
    env = dict(os.environ)

    for model_tag, model_name in [
        ("xlmr_base", "xlm-roberta-base"),
        ("mdeberta_v3", "microsoft/mdeberta-v3-base"),
    ]:
        run_dir = OUT_DIR / "ablation_512" / model_tag / "seed_42"
        summary_file = run_dir / "audit_summary.json"
        if not summary_file.exists():
            cmd = [
                sys.executable, "-m", "src.experiments.train_and_audit",
                "--manifest", str(manifest),
                "--model_name", model_name,
                "--output_dir", str(run_dir),
                "--max_length", "512",
                "--batch_size", "4",
                "--grad_accum", "4",
                "--epochs", "3",
                "--seed", "42",
                "--intensities", "0.3,1.0",
            ]
            print(f"[Ablation 512] Running {model_tag}...", flush=True)
            subprocess.run(cmd, check=True, env=env)
        summary[model_tag] = json.loads(summary_file.read_text(encoding="utf-8"))
    return summary


@torch.no_grad()
def eval_zeroshot_mlm_pll(n_samples: int = 300) -> Dict[str, Any]:
    """Zero-Shot Masked LM Pseudo-Log-Likelihood (Salazar et al., ACL 2020) using PhoBERT-v2.

    Samples 16 evenly spaced token positions per document and averages their masked
    log-probability under pretrained `vinai/phobert-base-v2`. Higher PLL => more predictable (AI).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = read_jsonl(PROCESSED_DIR / "pilot_indomain.jsonl")
    val_recs = [r for r in recs if r["split"] == "val" and r["label"] in (0, 1)][:n_samples]
    test_recs = [r for r in recs if r["split"] == "test" and r["label"] in (0, 1)][:n_samples]

    model_name = "vinai/phobert-base-v2"
    tok = AutoTokenizer.from_pretrained(model_name, cache_dir=str(CACHE_DIR / "hub"), local_files_only=True)
    mlm = AutoModelForMaskedLM.from_pretrained(model_name, cache_dir=str(CACHE_DIR / "hub"), local_files_only=True).to(device)
    mlm.eval()
    mask_id = tok.mask_token_id

    def score_texts(texts: List[str]) -> List[float]:
        scores: List[float] = []
        for raw in texts:
            seg = preprocess_for_phobert(raw)
            ids = tok(seg, truncation=True, max_length=256, return_tensors="pt")["input_ids"][0]
            L = int(ids.shape[0])
            if L < 6:
                scores.append(-10.0)
                continue
            # Pick up to 16 evenly spaced content positions (skip BOS=0 and EOS=L-1)
            k = min(16, L - 2)
            positions = np.linspace(1, L - 2, num=k, dtype=int).tolist()
            masked_batch = ids.unsqueeze(0).repeat(k, 1)
            targets = torch.tensor([ids[pos].item() for pos in positions], dtype=torch.long)
            for row_i, pos in enumerate(positions):
                masked_batch[row_i, pos] = mask_id

            masked_batch = masked_batch.to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = mlm(input_ids=masked_batch).logits.float()
            pos_logits = logits[torch.arange(k, device=device), torch.tensor(positions, device=device)]
            log_probs = F.log_softmax(pos_logits, dim=-1)
            ll = log_probs[torch.arange(k, device=device), targets.to(device)].mean().item()
            scores.append(float(ll))
        return scores

    val_labels = [int(r["label"]) for r in val_recs]
    test_labels = [int(r["label"]) for r in test_recs]
    test_texts = [r["text"] for r in test_recs]

    print(f"[ZeroShot MLM-PLL] Calibrating on {len(val_recs)} clean val docs...", flush=True)
    val_scores = score_texts([r["text"] for r in val_recs])
    tau = calibrate_threshold_at_fpr(val_labels, val_scores, target_fpr=0.01)

    conds = [
        ("clean", test_texts),
        ("diacritic_drop_p1.0", [apply_orthographic_transform(t, "diacritic_drop", 1.0, 42 + i) for i, t in enumerate(test_texts)]),
        ("tone_noise_p1.0", [apply_orthographic_transform(t, "tone_noise", 1.0, 42 + i) for i, t in enumerate(test_texts)]),
        ("unicode_nfd_p1.0", [apply_orthographic_transform(t, "unicode_nfd", 1.0, 42 + i) for i, t in enumerate(test_texts)]),
        ("teencode_p0.3", [apply_orthographic_transform(t, "teencode", 0.3, 42 + i) for i, t in enumerate(test_texts)]),
    ]
    rows = []
    clean_mask = None
    for cname, ctexts in conds:
        sc = score_texts(ctexts)
        auroc = compute_auroc(test_labels, sc)
        ev = evaluate_at_threshold(test_labels, sc, threshold=tau)
        asr = None
        if clean_mask is not None:
            base = sum(1 for h, y in zip(clean_mask, test_labels) if h and y == 1)
            flipped = sum(1 for h, y, s in zip(clean_mask, test_labels, sc) if h and y == 1 and s < tau)
            asr = (flipped / base) if base > 0 else 0.0
        else:
            clean_mask = [y == 1 and s >= tau for y, s in zip(test_labels, sc)]
        rows.append(
            {
                "condition": cname,
                "auroc": round(auroc, 4),
                "realized_tpr_at_clean_1pct_tau": round(ev["tpr"], 4),
                "realized_fpr_at_clean_1pct_tau": round(ev["fpr"], 4),
                "asr": round(asr, 4) if asr is not None else None,
            }
        )
        print(f"  [MLM-PLL PhoBERT] {cname}: AUROC={auroc:.4f} | TPR={ev['tpr']:.4f} | FPR={ev['fpr']:.4f}", flush=True)

    del mlm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"model": model_name, "n_eval": len(test_recs), "tau_clean_1pct": round(tau, 6), "results": rows}


def eval_cross_lingual_and_length() -> Dict[str, Any]:
    """Evaluate VI-trained detectors zero-shot on FAIDSet-EN (Cross-Lingual) & Cross-Length VI."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_test = read_jsonl(FAID_RAW / "test.jsonl")

    # 1. Cross-Lingual English test set (500 Human + 500 AI from FAIDSet-EN)
    rng = random.Random(42)
    en_human = [r for r in raw_test if r["label"] == "human-written" and len(VI_RE.findall(r["text"])) == 0 and 60 <= syllable_count(r["text"]) <= 400]
    en_ai = [r for r in raw_test if r["label"] == "LLM-generated" and len(VI_RE.findall(r["text"])) == 0 and 60 <= syllable_count(r["text"]) <= 400]
    rng.shuffle(en_human)
    rng.shuffle(en_ai)
    en_eval = en_human[:500] + en_ai[:500]
    en_texts = [r["text"] for r in en_eval]
    en_labels = [0 if r["label"] == "human-written" else 1 for r in en_eval]

    # 2. Cross-Length Vietnamese test sets from FAIDSet-VI (Short: 25-70 syl vs Long: 250-550 syl)
    vi_short_h = [r for r in raw_test if r["label"] == "human-written" and len(VI_RE.findall(r["text"])) >= 5 and 25 <= syllable_count(r["text"]) <= 70]
    vi_short_a = [r for r in raw_test if r["label"] == "LLM-generated" and len(VI_RE.findall(r["text"])) >= 5 and 25 <= syllable_count(r["text"]) <= 70]
    vi_long_h = [r for r in raw_test if r["label"] == "human-written" and len(VI_RE.findall(r["text"])) >= 8 and 250 <= syllable_count(r["text"]) <= 550]
    vi_long_a = [r for r in raw_test if r["label"] == "LLM-generated" and len(VI_RE.findall(r["text"])) >= 8 and 250 <= syllable_count(r["text"]) <= 550]
    rng.shuffle(vi_short_h); rng.shuffle(vi_short_a); rng.shuffle(vi_long_h); rng.shuffle(vi_long_a)
    n_s = min(200, len(vi_short_h), len(vi_short_a))
    n_l = min(200, len(vi_long_h), len(vi_long_a))
    short_texts = [r["text"] for r in vi_short_h[:n_s] + vi_short_a[:n_s]]
    short_labels = [0] * n_s + [1] * n_s
    long_texts = [r["text"] for r in vi_long_h[:n_l] + vi_long_a[:n_l]]
    long_labels = [0] * n_l + [1] * n_l
    print(f"[OOD Sets] EN={len(en_texts)} | VI-Short={len(short_texts)} | VI-Long={len(long_texts)}", flush=True)

    specs = [
        ("phobert_v2", "vinai/phobert-base-v2", RESULTS_DIR / "indomain" / "phobert_v2" / "seed_42", False),
        ("xlmr_base", "xlm-roberta-base", RESULTS_DIR / "indomain" / "xlmr_base" / "seed_42", False),
        ("mdeberta_v3", "microsoft/mdeberta-v3-base", RESULTS_DIR / "indomain" / "mdeberta_v3" / "seed_42", False),
        ("m3_phobert_v2", "vinai/phobert-base-v2", RESULTS_DIR / "mitigation_m3_lofo" / "cross_gen" / "phobert_v2" / "seed_42", True),
        ("m3_xlmr_base", "xlm-roberta-base", RESULTS_DIR / "mitigation_m3_lofo" / "cross_gen" / "xlmr_base" / "seed_42", True),
    ]

    ood_report: Dict[str, Any] = {}
    for tag, model_name, run_dir, use_m1 in specs:
        ckpt = run_dir / "best_model.pt"
        sdata = json.loads((run_dir / "audit_summary.json").read_text(encoding="utf-8"))
        tau = float(sdata.get("clean_1pct_fpr_threshold_raw", sdata.get("clean_1pct_tau")))
        use_phobert = "phobert" in model_name.lower()

        def preproc(t: str) -> str:
            x = canonicalize_vietnamese(t) if use_m1 else t
            return preprocess_for_phobert(x) if use_phobert else x

        tok = AutoTokenizer.from_pretrained(model_name, cache_dir=str(CACHE_DIR / "hub"), local_files_only=True)
        mod = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2, cache_dir=str(CACHE_DIR / "hub"), local_files_only=True
        ).to(device)
        mod.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

        ood_report[tag] = {}
        for split_key, txts, lbls in [
            ("cross_lingual_EN", en_texts, en_labels),
            ("cross_length_VI_short", short_texts, short_labels),
            ("cross_length_VI_long", long_texts, long_labels),
        ]:
            logits = predict_logits(mod, txts, lbls, tok, 256, 16, device, preproc)
            probs = apply_temperature_binary(logits, 1.0)
            auroc = compute_auroc(lbls, probs)
            ev = evaluate_at_threshold(lbls, probs, threshold=tau)
            ood_report[tag][split_key] = {
                "n": len(txts),
                "auroc": round(auroc, 4),
                "tpr_at_clean_1pct_tau": round(ev["tpr"], 4),
                "fpr_at_clean_1pct_tau": round(ev["fpr"], 4),
            }
            print(f"  [OOD] {tag:14s} | {split_key:22s}: AUROC={auroc:.4f} | TPR={ev['tpr']:.4f} | FPR={ev['fpr']:.4f}", flush=True)

        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return ood_report


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ablation = run_ablation_512()
    mlm_pll = eval_zeroshot_mlm_pll(n_samples=300)
    ood = eval_cross_lingual_and_length()

    out_json = OUT_DIR / "direction3_offline_report.json"
    out_json.write_text(
        json.dumps(
            {
                "ablation_512": ablation,
                "zeroshot_mlm_pll_phobert": mlm_pll,
                "ood_cross_lingual_and_length": ood,
                "elapsed_seconds": round(time.time() - t0, 1),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Done] Saved Direction 3 offline report -> {out_json} ({round(time.time()-t0, 1)}s)", flush=True)


if __name__ == "__main__":
    main()
