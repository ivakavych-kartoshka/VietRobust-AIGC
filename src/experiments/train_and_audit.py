"""Train a Vietnamese AI-text detector and run the full Q1/Q2 Robustness & Calibration Audit.

Hardware-optimized for NVIDIA RTX 4060 8GB (FP16 + gradient accumulation).
All Hugging Face caches and outputs are stored on D: drive under the project root.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache" / "huggingface"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
# Redirect heavy hub/dataset caches to D: drive while preserving default HF auth token
os.environ.setdefault("HF_DATASETS_CACHE", str(CACHE_DIR / "datasets"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(CACHE_DIR / "hub"))
os.environ.setdefault("HF_HUB_CACHE", str(CACHE_DIR / "hub"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.data.audit_and_split import read_jsonl
from src.evaluation.calibration_and_tokenizer import (
    apply_temperature_binary,
    compute_tokenizer_diagnostics,
    fit_temperature_binary,
    preprocess_for_phobert,
)
from src.evaluation.metrics import (
    bootstrap_ci,
    calibrate_threshold_at_fpr,
    compute_auroc,
    evaluate_at_threshold,
    expected_calibration_error,
)
from src.transforms.orthographic import (
    apply_orthographic_transform,
    canonicalize_vietnamese,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TextClsDataset(Dataset):
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer: Any,
        max_length: int = 256,
        preprocessor: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.texts = [preprocessor(t) if preprocessor is not None else t for t in texts]
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {"text": self.texts[idx], "label": self.labels[idx]}


def make_collate_fn(tokenizer: Any, max_length: int) -> Callable[[List[Dict[str, Any]]], Dict[str, torch.Tensor]]:
    def collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        enc = tokenizer(
            [b["text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc

    return collate


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    texts: List[str],
    labels: List[int],
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    device: torch.device,
    preprocessor: Optional[Callable[[str], str]] = None,
    use_fp16: bool = True,
) -> List[float]:
    """Return binary AI-vs-Human logit differences ``logit[1] - logit[0]``."""
    model.eval()
    ds = TextClsDataset(texts, labels, tokenizer, max_length=max_length, preprocessor=preprocessor)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer, max_length),
    )

    logits_out: List[float] = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", enabled=use_fp16 and device.type == "cuda"):
            out = model(**batch).logits
        diff = (out[:, 1] - out[:, 0]).float().cpu().tolist()
        logits_out.extend(diff)
    return logits_out


def audit_condition(
    name: str,
    model: torch.nn.Module,
    texts: List[str],
    labels: List[int],
    tokenizer: Any,
    max_length: int,
    eval_batch_size: int,
    device: torch.device,
    preprocessor: Optional[Callable[[str], str]],
    clean_threshold_raw: float,
    temperature: float,
    clean_threshold_cal: float,
    clean_ai_correct_mask: Optional[List[bool]] = None,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[float]]:
    logits = predict_logits(
        model, texts, labels, tokenizer, max_length, eval_batch_size, device, preprocessor
    )
    probs_raw = apply_temperature_binary(logits, temperature=1.0)
    probs_cal = apply_temperature_binary(logits, temperature=temperature)

    auroc, ci_lo, ci_hi = bootstrap_ci(
        labels, probs_raw, compute_auroc, n_resamples=n_bootstrap, seed=seed
    )
    eval_raw = evaluate_at_threshold(labels, probs_raw, threshold=clean_threshold_raw)
    eval_cal = evaluate_at_threshold(labels, probs_cal, threshold=clean_threshold_cal)
    ece_raw = expected_calibration_error(labels, probs_raw, n_bins=15)
    ece_cal = expected_calibration_error(labels, probs_cal, n_bins=15)
    tok_diag = compute_tokenizer_diagnostics(
        texts[: min(250, len(texts))],
        tokenizer=tokenizer,
        preprocessor=preprocessor,
        max_length=max_length,
    )

    # Attack Success Rate (ASR) on AI samples that were correctly detected when clean
    asr = None
    if clean_ai_correct_mask is not None:
        ai_flipped = 0
        ai_base = 0
        for is_clean_hit, y, p in zip(clean_ai_correct_mask, labels, probs_raw):
            if y == 1 and is_clean_hit:
                ai_base += 1
                if p < clean_threshold_raw:
                    ai_flipped += 1
        asr = (ai_flipped / ai_base) if ai_base > 0 else 0.0

    result = {
        "condition": name,
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "macro_f1_at_clean_1pct_tau": round(eval_raw["macro_f1"], 4),
        "realized_tpr_at_clean_1pct_tau": round(eval_raw["tpr"], 4),
        "realized_fpr_at_clean_1pct_tau": round(eval_raw["fpr"], 4),
        "ece_raw": round(ece_raw, 4),
        "ece_temp_scaled": round(ece_cal, 4),
        "realized_fpr_temp_scaled": round(eval_cal["fpr"], 4),
        "asr_on_clean_detected_ai": round(asr, 4) if asr is not None else None,
        "tokenizer_diagnostics": {k: round(v, 4) for k, v in tok_diag.items()},
    }
    return result, probs_raw


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & Audit Vietnamese AI-text detector")
    p.add_argument("--manifest", type=str, required=True, help="Path to pilot jsonl manifest")
    p.add_argument("--model_name", type=str, default="vinai/phobert-base-v2")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target_fpr", type=float, default=0.01)
    p.add_argument("--max_train_samples", type=int, default=0, help="0 = use all; >0 for smoke tests")
    p.add_argument("--max_eval_samples", type=int, default=0, help="0 = use all; >0 for smoke tests")
    p.add_argument("--intensities", type=str, default="0.3,1.0", help="Comma-separated transform intensities")
    p.add_argument("--n_bootstrap", type=int, default=300)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    t0 = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = read_jsonl(args.manifest)
    train_recs = [r for r in records if r["split"] == "train" and r["label"] in (0, 1)]
    val_recs = [r for r in records if r["split"] == "val" and r["label"] in (0, 1)]
    test_recs = [r for r in records if r["split"] == "test" and r["label"] in (0, 1)]

    if args.max_train_samples > 0:
        train_recs = train_recs[: args.max_train_samples]
    if args.max_eval_samples > 0:
        val_recs = val_recs[: args.max_eval_samples]
        test_recs = test_recs[: args.max_eval_samples]

    use_phobert_seg = "phobert" in args.model_name.lower()
    preprocessor = preprocess_for_phobert if use_phobert_seg else None

    print(f"[Setup] model={args.model_name} | device={device} | phobert_seg={use_phobert_seg}")
    print(f"[Data]  train={len(train_recs)} | val={len(val_recs)} | test={len(test_recs)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=str(CACHE_DIR / "hub"))
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, cache_dir=str(CACHE_DIR / "hub")
    ).to(device)

    train_ds = TextClsDataset(
        [r["text"] for r in train_recs],
        [int(r["label"]) for r in train_recs],
        tokenizer=tokenizer,
        max_length=args.max_length,
        preprocessor=preprocessor,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer, args.max_length),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_val_auroc = -1.0
    best_state_path = out_dir / "best_model.pt"
    val_texts = [r["text"] for r in val_recs]
    val_labels = [int(r["label"]) for r in val_recs]

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        val_logits = predict_logits(
            model, val_texts, val_labels, tokenizer, args.max_length, args.eval_batch_size, device, preprocessor
        )
        val_probs = apply_temperature_binary(val_logits, 1.0)
        val_auroc = compute_auroc(val_labels, val_probs)
        print(f"[Epoch {epoch}/{args.epochs}] train_loss={running_loss/len(train_loader):.4f} | val_auroc={val_auroc:.4f}")

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            torch.save(model.state_dict(), best_state_path)

    # Load best checkpoint for full audit
    model.load_state_dict(torch.load(best_state_path, map_location=device, weights_only=True))

    # Calibrate clean 1% FPR threshold & Temperature Scaling (M2) strictly on clean validation
    val_logits = predict_logits(
        model, val_texts, val_labels, tokenizer, args.max_length, args.eval_batch_size, device, preprocessor
    )
    val_probs_raw = apply_temperature_binary(val_logits, 1.0)
    temp = fit_temperature_binary(val_logits, val_labels)
    val_probs_cal = apply_temperature_binary(val_logits, temp)

    tau_raw = calibrate_threshold_at_fpr(val_labels, val_probs_raw, target_fpr=args.target_fpr)
    tau_cal = calibrate_threshold_at_fpr(val_labels, val_probs_cal, target_fpr=args.target_fpr)

    test_texts = [r["text"] for r in test_recs]
    test_labels = [int(r["label"]) for r in test_recs]

    audit_results: List[Dict[str, Any]] = []

    # 1. Clean test audit
    clean_res, clean_probs = audit_condition(
        "clean",
        model,
        test_texts,
        test_labels,
        tokenizer,
        args.max_length,
        args.eval_batch_size,
        device,
        preprocessor,
        tau_raw,
        temp,
        tau_cal,
        clean_ai_correct_mask=None,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    audit_results.append(clean_res)
    clean_ai_hit_mask = [y == 1 and p >= tau_raw for y, p in zip(test_labels, clean_probs)]

    # Save raw clean predictions for paired McNemar tests across models
    pred_path = out_dir / "predictions_clean.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for r, p in zip(test_recs, clean_probs):
            f.write(
                json.dumps(
                    {
                        "doc_id": r["doc_id"],
                        "label": int(r["label"]),
                        "generator": r.get("generator"),
                        "prob_ai": round(p, 6),
                        "pred_at_1pct_fpr": int(p >= tau_raw),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # 2. Controlled Orthographic Shift Suite (O1–O5)
    intensities = [float(x.strip()) for x in args.intensities.split(",") if x.strip()]
    families = ["diacritic_drop", "tone_noise", "unicode_nfd", "spacing_noise", "teencode"]

    for fam in families:
        fam_intensities = [1.0] if fam == "unicode_nfd" else intensities
        for p_val in fam_intensities:
            cond_name = f"{fam}_p{p_val}"
            shifted_texts = [
                apply_orthographic_transform(t, fam, intensity=p_val, seed=args.seed + i)
                for i, t in enumerate(test_texts)
            ]
            res, _ = audit_condition(
                cond_name,
                model,
                shifted_texts,
                test_labels,
                tokenizer,
                args.max_length,
                args.eval_batch_size,
                device,
                preprocessor,
                tau_raw,
                temp,
                tau_cal,
                clean_ai_correct_mask=clean_ai_hit_mask,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
            )
            audit_results.append(res)

            # Lightweight Mitigation M1 check on unicode_nfd and spacing_noise
            if fam in ("unicode_nfd", "spacing_noise") and p_val == max(fam_intensities):
                canon_texts = [canonicalize_vietnamese(t) for t in shifted_texts]
                m1_res, _ = audit_condition(
                    f"{cond_name}+M1_canonicalize",
                    model,
                    canon_texts,
                    test_labels,
                    tokenizer,
                    args.max_length,
                    args.eval_batch_size,
                    device,
                    preprocessor,
                    tau_raw,
                    temp,
                    tau_cal,
                    clean_ai_correct_mask=clean_ai_hit_mask,
                    n_bootstrap=args.n_bootstrap,
                    seed=args.seed,
                )
                audit_results.append(m1_res)

    summary = {
        "config": vars(args),
        "best_val_auroc": round(best_val_auroc, 4),
        "fitted_temperature": round(temp, 4),
        "clean_1pct_fpr_threshold_raw": round(tau_raw, 6),
        "clean_1pct_fpr_threshold_cal": round(tau_cal, 6),
        "elapsed_seconds": round(time.time() - t0, 1),
        "audit_results": audit_results,
    }
    summary_path = out_dir / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved audit summary -> {summary_path} ({summary['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
