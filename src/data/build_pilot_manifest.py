"""Build leak-free Vietnamese pilot manifests from FAIDSet on D: drive.

Generates three clean, deduplicated manifests under ``data/processed/``:
  1. ``pilot_indomain.jsonl``         (5,000 balanced Human vs. LLM-generated across 4 LLM families)
  2. ``pilot_cross_gen.jsonl``        (Train/Val on GPT+Llama; Test on unseen Gemini+DeepSeek)
  3. ``pilot_collaborative_test.jsonl`` (1,000 Human-LLM collaborative samples from official test split)
  4. ``dataset_audit_report.json``    (Full audit statistics for reproducibility & paper Table 1)
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from src.data.audit_and_split import (
    enrich_and_deduplicate,
    read_jsonl,
    verify_no_group_leakage,
    write_jsonl,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FAID_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "FAIDSet"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]"
)


def is_vietnamese_text(text: str, min_vi_chars: int = 8) -> bool:
    return len(VI_DIACRITIC_RE.findall(text)) >= min_vi_chars


def load_faidset_vietnamese(min_syllables: int = 40, max_syllables: int = 600) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_records: List[Dict[str, Any]] = []
    split_map = {"train.jsonl": "train", "valid.jsonl": "val", "test.jsonl": "test"}

    for filename, split_name in split_map.items():
        path = FAID_RAW_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing FAIDSet file: {path}. Run download_datasets.py first.")
        rows = read_jsonl(path)
        for idx, r in enumerate(rows):
            text = str(r.get("text", "")).strip()
            if not is_vietnamese_text(text):
                continue
            raw_label = str(r.get("label", "")).strip()
            model_name = str(r.get("model", "unknown")).strip().lower()

            if raw_label == "human-written":
                binary_label = 0
                label_name = "human"
            elif raw_label == "LLM-generated":
                binary_label = 1
                label_name = "ai"
            else:
                binary_label = 2
                label_name = "collaborative"

            raw_records.append(
                {
                    "doc_id": f"faid_{split_name}_{r.get('id', idx)}_{label_name}_{model_name}",
                    "source_group_id": f"faid_{split_name}_{r.get('id', idx)}_{idx}",
                    "text": text,
                    "label": binary_label,
                    "label_name": label_name,
                    "raw_label": raw_label,
                    "source_dataset": "faidset",
                    "domain": "academic",
                    "generator": model_name,
                    "split": split_name,
                }
            )

    kept, audit_stats = enrich_and_deduplicate(
        raw_records,
        min_syllables=min_syllables,
        max_syllables=max_syllables,
    )
    return kept, audit_stats


def sample_balanced_by_generator(
    records: List[Dict[str, Any]],
    n_human: int,
    n_ai: int,
    allowed_generators: List[str],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    humans = [r for r in records if r["label"] == 0]
    rng.shuffle(humans)
    selected_humans = humans[: min(n_human, len(humans))]

    by_gen: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["label"] == 1 and r["generator"] in allowed_generators:
            by_gen[r["generator"]].append(r)

    per_gen = n_ai // max(1, len(allowed_generators))
    selected_ai: List[Dict[str, Any]] = []
    for gen in sorted(allowed_generators):
        pool = by_gen[gen]
        rng.shuffle(pool)
        selected_ai.extend(pool[: min(per_gen, len(pool))])

    # Top up if needed due to integer division
    if len(selected_ai) < n_ai:
        used_ids = {r["doc_id"] for r in selected_ai}
        remainder = [
            r for gen in sorted(allowed_generators) for r in by_gen[gen] if r["doc_id"] not in used_ids
        ]
        rng.shuffle(remainder)
        selected_ai.extend(remainder[: n_ai - len(selected_ai)])

    combined = selected_humans + selected_ai
    rng.shuffle(combined)
    return combined


def summarize_manifest(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_split = defaultdict(list)
    for r in records:
        by_split[r["split"]].append(r)

    summary: Dict[str, Any] = {"total": len(records), "splits": {}}
    for sp, items in sorted(by_split.items()):
        syls = [x["syllable_len"] for x in items]
        summary["splits"][sp] = {
            "count": len(items),
            "labels": dict(Counter(x["label_name"] for x in items)),
            "generators": dict(Counter(x["generator"] for x in items)),
            "unicode_forms": dict(Counter(x["unicode_form"] for x in items)),
            "mean_syllables": round(sum(syls) / max(1, len(syls)), 1),
        }
    return summary


def main(seed: int = 42) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    all_vi, audit_stats = load_faidset_vietnamese(min_syllables=40, max_syllables=600)

    by_split = defaultdict(list)
    for r in all_vi:
        by_split[r["split"]].append(r)

    all_gens = ["gpt", "llama", "gemini", "deepseek"]
    seen_gens = ["gpt", "llama"]
    unseen_gens = ["gemini", "deepseek"]

    # 1. Pilot In-Domain (3,000 train / 1,000 val / 1,000 test = 5,000 docs)
    indomain = (
        sample_balanced_by_generator(by_split["train"], 1500, 1500, all_gens, seed=seed)
        + sample_balanced_by_generator(by_split["val"], 500, 500, all_gens, seed=seed + 1)
        + sample_balanced_by_generator(by_split["test"], 500, 500, all_gens, seed=seed + 2)
    )
    assert verify_no_group_leakage(indomain), "Leakage detected in pilot_indomain!"
    write_jsonl(indomain, PROCESSED_DIR / "pilot_indomain.jsonl")

    # 2. Pilot Cross-Generator Holdout (Train/Val: GPT+Llama; Test: Gemini+DeepSeek)
    cross_gen = (
        sample_balanced_by_generator(by_split["train"], 1500, 1500, seen_gens, seed=seed + 10)
        + sample_balanced_by_generator(by_split["val"], 500, 500, seen_gens, seed=seed + 11)
        + sample_balanced_by_generator(by_split["test"], 500, 500, unseen_gens, seed=seed + 12)
    )
    assert verify_no_group_leakage(cross_gen), "Leakage detected in pilot_cross_gen!"
    write_jsonl(cross_gen, PROCESSED_DIR / "pilot_cross_gen.jsonl")

    # 3. Collaborative Shift Test Set (1,000 samples from official test split)
    collab_pool = [r for r in by_split["test"] if r["label"] == 2]
    rng = random.Random(seed + 20)
    rng.shuffle(collab_pool)
    collab_test = collab_pool[: min(1000, len(collab_pool))]
    write_jsonl(collab_test, PROCESSED_DIR / "pilot_collaborative_test.jsonl")

    report = {
        "raw_vi_audit": audit_stats,
        "pilot_indomain": summarize_manifest(indomain),
        "pilot_cross_gen": summarize_manifest(cross_gen),
        "pilot_collaborative_test": summarize_manifest(collab_test),
    }
    report_path = PROCESSED_DIR / "dataset_audit_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved manifests & report -> {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
