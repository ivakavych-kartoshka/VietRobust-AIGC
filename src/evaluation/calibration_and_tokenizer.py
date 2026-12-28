"""Post-hoc calibration (Temperature Scaling) and Vietnamese tokenizer diagnostics.

Supports RQ3 (Tokenizer-Induced Collapse: fertility, OOV rate, sequence expansion)
and RQ4 (Lightweight Mitigation M2: Temperature Scaling for ECE reduction).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from src.data.audit_and_split import syllable_count


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def fit_temperature_binary(
    logits: Sequence[float],
    y_true: Sequence[int],
    bounds: tuple[float, float] = (0.1, 10.0),
) -> float:
    """Fit a scalar temperature ``T > 0`` minimizing binary NLL on clean validation."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    if z.shape != y.shape or z.size == 0:
        raise ValueError("logits and y_true must be non-empty arrays of equal shape")

    def nll(temp: float) -> float:
        p = _sigmoid(z / temp)
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=bounds, method="bounded")
    return float(res.x)


def apply_temperature_binary(logits: Sequence[float], temperature: float) -> List[float]:
    """Convert raw binary logits to calibrated probabilities via ``sigmoid(z / T)``."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    z = np.asarray(logits, dtype=np.float64)
    return _sigmoid(z / temperature).tolist()


def compute_tokenizer_diagnostics(
    texts: Sequence[str],
    tokenizer: Any,
    preprocessor: Optional[Callable[[str], str]] = None,
    max_length: Optional[int] = None,
) -> Dict[str, float]:
    """Measure tokenization fertility, OOV (<unk>) rate, and truncation rate.

    Designed for RQ3 to contrast Word-Segmented BPE (PhoBERT) vs. SentencePiece
    (XLM-R, mDeBERTa-v3) under Vietnamese orthographic perturbations.
    """
    if not texts:
        raise ValueError("texts must be non-empty")

    unk_id = getattr(tokenizer, "unk_token_id", None)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    fertilities: List[float] = []
    unk_rates: List[float] = []
    token_counts: List[int] = []
    truncated_count = 0

    for raw in texts:
        processed = preprocessor(raw) if preprocessor is not None else raw
        syl = max(1, syllable_count(raw))

        encoded = tokenizer(
            processed,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )
        ids: List[int] = encoded["input_ids"]
        content_ids = [i for i in ids if i not in special_ids or i == unk_id]
        n_tok = len(content_ids)

        token_counts.append(n_tok)
        fertilities.append(n_tok / syl)
        if unk_id is not None and n_tok > 0:
            unk_rates.append(sum(1 for i in content_ids if i == unk_id) / n_tok)
        else:
            unk_rates.append(0.0)

        if max_length is not None and (n_tok + 2) > max_length:
            truncated_count += 1

    return {
        "mean_tokens": float(np.mean(token_counts)),
        "mean_fertility_tok_per_syl": float(np.mean(fertilities)),
        "std_fertility": float(np.std(fertilities)),
        "mean_unk_rate": float(np.mean(unk_rates)),
        "truncation_rate": float(truncated_count / len(texts)),
    }


def preprocess_for_phobert(text: str) -> str:
    """Apply Vietnamese word segmentation (pyvi) required by PhoBERT."""
    try:
        from pyvi import ViTokenizer  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pyvi is required for PhoBERT word segmentation. Install via `pip install pyvi`."
        ) from exc
    return ViTokenizer.tokenize(text)
