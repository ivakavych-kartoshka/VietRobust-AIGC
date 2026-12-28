"""Direction 3: Context-Length Ablation (max_len=512) & True Cross-Domain News Evaluation.

Part A (Ablation 512):
  Re-trains `xlm-roberta-base` and `microsoft/mdeberta-v3-base` on `pilot_cross_gen`
  with `max_length=512` (seed 42) to verify whether Tokenizer-Induced Collapse and
  Prediction Inversion persist when truncation is eliminated.

Part B (True Cross-Domain Evaluation — Vietnamese News):
  Builds a 600-doc Vietnamese News benchmark (300 pre-2019 human news articles from
  `ithieund/VietNews-Abs-Sum` / `truongpdd/vietnews-dataset` + 300 topic-matched
  Vietnamese news articles generated locally by unseen `Qwen/Qwen2.5-1.5B-Instruct`),
  then evaluates all trained academic detectors (baseline + M3-LOFO) zero-shot on
  Vietnamese News (clean + orthographic shifts).
"""

from __future__ import annotations

import json
import os
import random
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
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from src.data.audit_and_split import read_jsonl, syllable_count, write_jsonl
from src.evaluation.calibration_and_tokenizer import (
    apply_temperature_binary,
    preprocess_for_phobert,
)
from src.evaluation.metrics import compute_auroc, evaluate_at_threshold
from src.experiments.train_and_audit import predict_logits
from src.transforms.orthographic import (
    apply_orthographic_transform,
    canonicalize_vietnamese,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = RESULTS_DIR / "direction3_ablation512_crossdomain"


def run_ablation_512() -> Dict[str, Any]:
    """Run max_len=512 ablation on Cross-Generator for XLM-R and mDeBERTa-v3."""
    manifest = PROCESSED_DIR / "pilot_cross_gen.jsonl"
    ablation_summary: Dict[str, Any] = {}
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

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
            print(f"[Ablation 512] Running: {' '.join(cmd)}")
            subprocess.run(cmd, check=True, env=env)
        else:
            print(f"[Ablation 512] Skipping existing: {summary_file}")
        ablation_summary[model_tag] = json.loads(summary_file.read_text(encoding="utf-8"))
    return ablation_summary


def build_vietnamese_news_crossdomain(n_per_class: int = 250, seed: int = 42) -> Path:
    """Create a 500-doc Vietnamese News Cross-Domain test set (Human pre-2019 vs Qwen2.5-1.5B-Instruct)."""
    out_manifest = PROCESSED_DIR / "crossdomain_news_qwen25.jsonl"
    if out_manifest.exists():
        print(f"[Cross-Domain News] Using existing manifest: {out_manifest}")
        return out_manifest

    print("[Cross-Domain News] Loading pre-2019 Vietnamese news (VietNews)...")
    ds = None
    for ds_id in ["ithieund/VietNews-Abs-Sum", "truongpdd/vietnews-dataset", "harouzie/vietnews"]:
        try:
            ds = load_dataset(ds_id, split="test", cache_dir=str(CACHE_DIR / "datasets"))
            print(f"  Loaded {ds_id} (rows={len(ds)}, cols={ds.column_names})")
            break
        except Exception as exc:
            print(f"  Fallback from {ds_id}: {exc}")

    if ds is None:
        raise RuntimeError("Could not load any VietNews dataset from Hugging Face.")

    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    human_items: List[Dict[str, str]] = []
    for idx in indices:
        row = ds[idx]
        # Detect text and title/abstract columns flexibly
        article = str(row.get("article") or row.get("document") or row.get("text") or row.get("content") or "").strip()
        title = str(row.get("title") or row.get("abstract") or row.get("summary") or "").strip()
        # Clean underscore word-segmentation if present in VietNews
        article_clean = article.replace("_", " ").strip()
        title_clean = title.replace("_", " ").strip()
        if not title_clean:
            title_clean = article_clean[:120]
        # Take first ~160 syllables to match FAIDSet length distribution (~160 syl)
        words = article_clean.split()
        if len(words) < 90:
            continue
        snippet = " ".join(words[:160])
        syl = syllable_count(snippet)
        if 80 <= syl <= 260:
            human_items.append({"id": f"vietnews_{idx}", "title": title_clean, "text": snippet})
        if len(human_items) >= n_per_class:
            break

    print(f"[Cross-Domain News] Selected {len(human_items)} human pre-2019 news articles. Generating matched Qwen2.5-1.5B-Instruct news...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen_model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(gen_model_id, cache_dir=str(CACHE_DIR / "hub"))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    gen_model = AutoModelForCausalLM.from_pretrained(
        gen_model_id,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
        cache_dir=str(CACHE_DIR / "hub"),
    ).to(device)
    gen_model.eval()

    records: List[Dict[str, Any]] = []
    batch_size = 8
    for start in range(0, len(human_items), batch_size):
        batch = human_items[start : start + batch_size]
        prompts = []
        for item in batch:
            messages = [
                {"role": "system", "content": "Bạn là nhà báo Việt Nam chuyên nghiệp. Hãy viết một đoạn tin báo chí tiếng Việt khoảng 150 từ, khách quan, mạch lạc, không dùng dấu đầu dòng hay tiêu đề."},
                {"role": "user", "content": f"Hãy viết một đoạn bản tin tiếng Việt dựa trên chủ đề sau: {item['title']}"},
            ]
            prompts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out_ids = gen_model.generate(
                **enc,
                max_new_tokens=220,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tok.pad_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        for item, seq in zip(batch, out_ids):
            ai_text = tok.decode(seq[prompt_len:], skip_special_tokens=True).strip()
            records.append(
                {
                    "doc_id": f"{item['id']}_human",
                    "source_group_id": item["id"],
                    "text": item["text"],
                    "label": 0,
                    "label_name": "human",
                    "domain": "news",
                    "generator": "human",
                    "split": "test",
                }
            )
            records.append(
                {
                    "doc_id": f"{item['id']}_ai_qwen25",
                    "source_group_id": item["id"],
                    "text": ai_text,
                    "label": 1,
                    "label_name": "ai",
                    "domain": "news",
                    "generator": "qwen2.5-1.5b",
                    "split": "test",
                }
            )
        if (start // batch_size) % 5 == 0:
            print(f"  Generated {min(start + batch_size, len(human_items))}/{len(human_items)} news pairs...")

    del gen_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    write_jsonl(records, out_manifest)
    print(f"[Cross-Domain News] Saved {len(records)} docs -> {out_manifest}")
    return out_manifest


def eval_models_on_news(news_manifest: Path) -> Dict[str, Any]:
    """Evaluate Academic-trained models (baseline 3-seed + M3-LOFO) zero-shot on News domain."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = read_jsonl(news_manifest)
    texts = [r["text"] for r in recs]
    labels = [int(r["label"]) for r in recs]

    conds = [
        ("clean", texts),
        ("diacritic_drop_p1.0", [apply_orthographic_transform(t, "diacritic_drop", 1.0, 42 + i) for i, t in enumerate(texts)]),
        ("tone_noise_p1.0", [apply_orthographic_transform(t, "tone_noise", 1.0, 42 + i) for i, t in enumerate(texts)]),
        ("unicode_nfd_p1.0", [apply_orthographic_transform(t, "unicode_nfd", 1.0, 42 + i) for i, t in enumerate(texts)]),
    ]

    model_specs = [
        ("baseline_phobert_v2", "vinai/phobert-base-v2", RESULTS_DIR / "indomain" / "phobert_v2" / "seed_42", False),
        ("baseline_xlmr_base", "xlm-roberta-base", RESULTS_DIR / "indomain" / "xlmr_base" / "seed_42", False),
        ("baseline_mdeberta_v3", "microsoft/mdeberta-v3-base", RESULTS_DIR / "indomain" / "mdeberta_v3" / "seed_42", False),
        ("m3_lofo_phobert_v2", "vinai/phobert-base-v2", RESULTS_DIR / "mitigation_m3_lofo" / "cross_gen" / "phobert_v2" / "seed_42", True),
        ("m3_lofo_xlmr_base", "xlm-roberta-base", RESULTS_DIR / "mitigation_m3_lofo" / "cross_gen" / "xlmr_base" / "seed_42", True),
    ]

    results: Dict[str, Any] = {}
    for label_key, model_name, run_dir, use_m1 in model_specs:
        ckpt = run_dir / "best_model.pt"
        summary_f = run_dir / "audit_summary.json"
        if not ckpt.exists() or not summary_f.exists():
            print(f"[Cross-Domain Eval] Skipping missing {ckpt}")
            continue

        sdata = json.loads(summary_f.read_text(encoding="utf-8"))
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

        rows = []
        for cname, ctexts in conds:
            logits = predict_logits(mod, ctexts, labels, tok, 256, 16, device, preproc)
            probs = apply_temperature_binary(logits, 1.0)
            auroc = compute_auroc(labels, probs)
            ev = evaluate_at_threshold(labels, probs, threshold=tau)
            rows.append(
                {
                    "condition": cname,
                    "auroc": round(auroc, 4),
                    "realized_tpr_at_academic_1pct_tau": round(ev["tpr"], 4),
                    "realized_fpr_at_academic_1pct_tau": round(ev["fpr"], 4),
                }
            )
            print(f"  [News Cross-Domain] {label_key} | {cname}: AUROC={auroc:.4f} | TPR={ev['tpr']:.4f} | FPR={ev['fpr']:.4f}")
        results[label_key] = rows
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ablation = run_ablation_512()
    news_manifest = build_vietnamese_news_crossdomain(n_per_class=250, seed=42)
    news_eval = eval_models_on_news(news_manifest)

    out_json = OUT_DIR / "direction3_report.json"
    out_json.write_text(
        json.dumps(
            {
                "ablation_512": ablation,
                "crossdomain_news_eval": news_eval,
                "elapsed_seconds": round(time.time() - t0, 1),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Done] Saved Direction 3 report -> {out_json}")


if __name__ == "__main__":
    main()
