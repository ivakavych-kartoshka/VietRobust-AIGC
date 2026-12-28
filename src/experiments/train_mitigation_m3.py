"""Direction 2: Mitigation M3 — Leave-One-Family-Out (LOFO) Orthographic-Aware Training.

Strict cross-transformation generalization design (no attack memorization):
  - During training, every document is canonicalized (M1) and with probability 0.50
    corrupted ONLY with `diacritic_drop` (p ~ Uniform[0.2, 1.0]).
  - Never seen during training: `tone_noise` (O2), `spacing_noise` (O4), `teencode` (O5),
    and `unicode_nfd` (O3, handled by M1 pre-inference).
  - Evaluates whether learning diacritic-invariance transfers zero-shot to UNSEEN
    orthographic families while preserving clean AUROC and 1% FPR reliability.

Runs 100% offline from cached models on D: drive.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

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
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.data.audit_and_split import read_jsonl
from src.evaluation.calibration_and_tokenizer import (
    apply_temperature_binary,
    fit_temperature_binary,
    preprocess_for_phobert,
)
from src.evaluation.metrics import (
    calibrate_threshold_at_fpr,
    compute_auroc,
)
from src.experiments.train_and_audit import (
    audit_condition,
    make_collate_fn,
    predict_logits,
    set_seed,
)
from src.transforms.orthographic import (
    apply_orthographic_transform,
    canonicalize_vietnamese,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT_ROOT = PROJECT_ROOT / "results" / "mitigation_m3_lofo"


class LOFOAugmentDataset(Dataset):
    """Dynamic on-the-fly LOFO augmentation using ONLY `diacritic_drop`."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        aug_prob: float = 0.5,
        preprocessor: Optional[Callable[[str], str]] = None,
        seed: int = 42,
    ) -> None:
        self.texts = [canonicalize_vietnamese(t) for t in texts]
        self.labels = labels
        self.aug_prob = aug_prob
        self.preprocessor = preprocessor
        self.rng = random.Random(seed)
        self.call_idx = 0

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        txt = self.texts[idx]
        self.call_idx += 1
        if self.rng.random() < self.aug_prob:
            p = self.rng.uniform(0.2, 1.0)
            txt = apply_orthographic_transform(txt, "diacritic_drop", intensity=p, seed=self.call_idx)
        if self.preprocessor is not None:
            txt = self.preprocessor(txt)
        return {"text": txt, "label": self.labels[idx]}


def train_and_eval_m3(
    setting: str,
    manifest_path: Path,
    model_tag: str,
    model_name: str,
    seed: int = 42,
    epochs: int = 3,
) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = OUT_ROOT / setting / model_tag / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "audit_summary.json"
    if summary_path.exists():
        print(f"[Skip M3] Already exists: {summary_path}")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    records = read_jsonl(manifest_path)
    train_recs = [r for r in records if r["split"] == "train" and r["label"] in (0, 1)]
    val_recs = [r for r in records if r["split"] == "val" and r["label"] in (0, 1)]
    test_recs = [r for r in records if r["split"] == "test" and r["label"] in (0, 1)]

    use_phobert = "phobert" in model_name.lower()

    def preproc_with_m1(t: str) -> str:
        c = canonicalize_vietnamese(t)
        return preprocess_for_phobert(c) if use_phobert else c

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(CACHE_DIR / "hub"))
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, cache_dir=str(CACHE_DIR / "hub")
    ).to(device)

    train_ds = LOFOAugmentDataset(
        [r["text"] for r in train_recs],
        [int(r["label"]) for r in train_recs],
        aug_prob=0.5,
        preprocessor=preprocess_for_phobert if use_phobert else None,
        seed=seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=8,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer, 256),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    grad_accum = 2
    total_steps = max(1, (len(train_loader) // grad_accum) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    val_texts = [r["text"] for r in val_recs]
    val_labels = [int(r["label"]) for r in val_recs]
    best_val_auroc = -1.0
    best_ckpt = out_dir / "best_model.pt"

    print(f"[M3-LOFO] {setting}/{model_tag}/seed_{seed} (train ONLY with clean + diacritic_drop)")
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss_sum = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = model(**batch).loss / grad_accum
            scaler.scale(loss).backward()
            loss_sum += loss.item() * grad_accum
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        v_logits = predict_logits(model, val_texts, val_labels, tokenizer, 256, 16, device, preproc_with_m1)
        v_probs = apply_temperature_binary(v_logits, 1.0)
        v_auroc = compute_auroc(val_labels, v_probs)
        print(f"  [Epoch {ep}/{epochs}] loss={loss_sum/len(train_loader):.4f} | val_auroc={v_auroc:.4f}")
        if v_auroc > best_val_auroc:
            best_val_auroc = v_auroc
            torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    v_logits = predict_logits(model, val_texts, val_labels, tokenizer, 256, 16, device, preproc_with_m1)
    v_probs_raw = apply_temperature_binary(v_logits, 1.0)
    temp = fit_temperature_binary(v_logits, val_labels)
    v_probs_cal = apply_temperature_binary(v_logits, temp)
    tau_raw = calibrate_threshold_at_fpr(val_labels, v_probs_raw, target_fpr=0.01)
    tau_cal = calibrate_threshold_at_fpr(val_labels, v_probs_cal, target_fpr=0.01)

    test_texts = [r["text"] for r in test_recs]
    test_labels = [int(r["label"]) for r in test_recs]

    audit_results: List[Dict[str, Any]] = []
    clean_res, clean_probs = audit_condition(
        "clean", model, test_texts, test_labels, tokenizer, 256, 16, device,
        preproc_with_m1, tau_raw, temp, tau_cal, None, n_bootstrap=200, seed=seed,
    )
    audit_results.append(clean_res)
    clean_mask = [y == 1 and p >= tau_raw for y, p in zip(test_labels, clean_probs)]

    # Evaluate SEEN transform (diacritic_drop) + UNSEEN transforms (tone_noise, spacing_noise, teencode, unicode_nfd)
    eval_specs = [
        ("diacritic_drop", 0.3),
        ("diacritic_drop", 1.0),
        ("tone_noise", 0.3),
        ("tone_noise", 1.0),
        ("unicode_nfd", 1.0),
        ("spacing_noise", 0.3),
        ("spacing_noise", 1.0),
        ("teencode", 0.3),
        ("teencode", 1.0),
    ]
    for fam, p_val in eval_specs:
        shifted = [apply_orthographic_transform(t, fam, intensity=p_val, seed=seed + i) for i, t in enumerate(test_texts)]
        res, _ = audit_condition(
            f"{fam}_p{p_val}", model, shifted, test_labels, tokenizer, 256, 16, device,
            preproc_with_m1, tau_raw, temp, tau_cal, clean_mask, n_bootstrap=200, seed=seed,
        )
        audit_results.append(res)
        print(f"  [Audit] {fam}_p{p_val}: AUROC={res['auroc']} | TPR={res['realized_tpr_at_clean_1pct_tau']} | ASR={res['asr_on_clean_detected_ai']}")

    summary = {
        "setting": setting,
        "model_tag": model_tag,
        "model_name": model_name,
        "seed": seed,
        "mitigation": "M3_LOFO_diacritic_drop_plus_M1",
        "best_val_auroc": round(best_val_auroc, 4),
        "clean_1pct_tau": round(tau_raw, 6),
        "elapsed_seconds": round(time.time() - t0, 1),
        "audit_results": audit_results,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Run Direction 2: M3 LOFO Orthographic-Aware Training")
    p.add_argument("--seeds", type=str, default="42,102,202")
    args = p.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # Run on Cross-Generator (hardest, most informative setting) for PhoBERT-v2 & XLM-R-base across 3 seeds
    manifest = PROCESSED_DIR / "pilot_cross_gen.jsonl"
    models = [
        ("phobert_v2", "vinai/phobert-base-v2"),
        ("xlmr_base", "xlm-roberta-base"),
    ]
    for model_tag, model_name in models:
        for seed in seeds:
            train_and_eval_m3("cross_gen", manifest, model_tag, model_name, seed=seed, epochs=3)

    # Aggregate 3-seed Mean ± Std summary
    lines = [
        "# Mitigation M3 (LOFO: Trained on Clean + Diacritic-Drop Only) — Cross-Generator (3 Seeds)",
        "",
        "| Model | Condition | Seen in Train? | AUROC | TPR@1%CleanTau | Realized FPR | ASR |",
        "|---|---|:---:|---:|---:|---:|---:|",
    ]
    for model_tag, _ in models:
        runs = [
            json.loads((OUT_ROOT / "cross_gen" / model_tag / f"seed_{s}" / "audit_summary.json").read_text(encoding="utf-8"))
            for s in seeds
        ]
        cond_names = [r["condition"] for r in runs[0]["audit_results"]]
        for ci, cond in enumerate(cond_names):
            rows = [run["audit_results"][ci] for run in runs]
            seen_tag = "Clean" if cond == "clean" else ("Seen" if cond.startswith("diacritic_drop") else "**Unseen**")
            def f(k: str) -> str:
                vals = [x[k] for x in rows if x[k] is not None]
                return "-" if not vals else f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"
            lines.append(
                f"| `{model_tag}` | `{cond}` | {seen_tag} | {f('auroc')} | "
                f"{f('realized_tpr_at_clean_1pct_tau')} | {f('realized_fpr_at_clean_1pct_tau')} | {f('asr_on_clean_detected_ai')} |"
            )

    md_path = OUT_ROOT / "m3_lofo_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Done] Saved M3 LOFO summary -> {md_path}")


if __name__ == "__main__":
    main()
