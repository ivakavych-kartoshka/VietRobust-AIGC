"""Dataset audit, exact deduplication, and leak-free source-group splitting."""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


def normalize_for_hash(text: str) -> str:
    """Normalize text solely for exact-duplicate detection."""
    nfc = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\s+", " ", nfc).strip()


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def detect_unicode_form(text: str) -> str:
    is_nfc = unicodedata.is_normalized("NFC", text)
    is_nfd = unicodedata.is_normalized("NFD", text)
    if is_nfc and is_nfd:
        return "ASCII_OR_BOTH"
    if is_nfc:
        return "NFC"
    if is_nfd:
        return "NFD"
    return "MIXED"


def syllable_count(text: str) -> int:
    return len(re.findall(r"\w+", text, flags=re.UNICODE))


def enrich_and_deduplicate(
    records: Iterable[Dict[str, Any]],
    min_syllables: int = 1,
    max_syllables: int = 10_000,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Audit text metadata, filter out-of-range lengths, and remove exact duplicates."""
    seen_hashes = set()
    kept: List[Dict[str, Any]] = []
    stats = Counter()

    for rec in records:
        stats["total_input"] += 1
        text = str(rec.get("text", "")).strip()
        if not text:
            stats["dropped_empty"] += 1
            continue

        syl = syllable_count(text)
        if syl < min_syllables or syl > max_syllables:
            stats["dropped_length"] += 1
            continue

        h = text_sha256(text)
        if h in seen_hashes:
            stats["dropped_duplicate"] += 1
            continue
        seen_hashes.add(h)

        enriched = dict(rec)
        enriched["char_len"] = len(text)
        enriched["syllable_len"] = syl
        enriched["unicode_form"] = detect_unicode_form(text)
        enriched["text_hash"] = h
        if "source_group_id" not in enriched or not enriched["source_group_id"]:
            enriched["source_group_id"] = str(enriched.get("doc_id", h[:16]))
        kept.append(enriched)
        stats["kept"] += 1

    return kept, dict(stats)


def source_group_split(
    records: Sequence[Dict[str, Any]],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Assign train/val/test splits strictly at the ``source_group_id`` level.

    Guarantees zero overlap of ``source_group_id`` across splits to prevent
    source-document data leakage.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        gid = str(rec["source_group_id"])
        groups[gid].append(rec)

    group_ids = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    n = len(group_ids)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    train_ids = set(group_ids[:n_train])
    val_ids = set(group_ids[n_train : n_train + n_val])
    test_ids = set(group_ids[n_train + n_val :])

    assigned: List[Dict[str, Any]] = []
    for rec in records:
        gid = str(rec["source_group_id"])
        item = dict(rec)
        if gid in train_ids:
            item["split"] = "train"
        elif gid in val_ids:
            item["split"] = "val"
        elif gid in test_ids:
            item["split"] = "test"
        else:
            raise RuntimeError(f"Unassigned source_group_id: {gid}")
        assigned.append(item)

    return assigned


def verify_no_group_leakage(records: Sequence[Dict[str, Any]]) -> bool:
    """Return True iff no ``source_group_id`` appears in more than one split."""
    group_splits: Dict[str, set] = defaultdict(set)
    for rec in records:
        group_splits[str(rec["source_group_id"])].add(str(rec["split"]))
    return all(len(splits) == 1 for splits in group_splits.values())


def write_jsonl(records: Iterable[Dict[str, Any]], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
