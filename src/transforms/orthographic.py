"""Controlled Vietnamese orthographic transformations (O1–O5).

All transformations are deterministic given ``seed`` and support a controlled
perturbation intensity ``p in [0.0, 1.0]`` so that causal robustness curves can
be measured cleanly without external APIs.
"""

from __future__ import annotations

import random
import re
import unicodedata
from typing import Callable, Dict, List, Tuple

# Vowel tone-swap pairs common in Vietnamese typing / regional confusion:
# hỏi <-> ngã (most frequent confusion), sắc <-> nặng, huyền <-> ngang.
_TONE_SWAP_GROUPS: Tuple[Tuple[str, str], ...] = (
    # a
    ("ả", "ã"), ("á", "ạ"), ("à", "a"),
    ("Ả", "Ã"), ("Á", "Ạ"), ("À", "A"),
    # ă
    ("ẳ", "ẵ"), ("ắ", "ặ"), ("ằ", "ă"),
    ("Ẳ", "Ẵ"), ("Ắ", "Ặ"), ("Ằ", "Ă"),
    # â
    ("ẩ", "ẫ"), ("ấ", "ậ"), ("ầ", "â"),
    ("Ẩ", "Ẫ"), ("Ấ", "Ậ"), ("Ầ", "Â"),
    # e
    ("ẻ", "ẽ"), ("é", "ẹ"), ("è", "e"),
    ("Ẻ", "Ẽ"), ("É", "Ẹ"), ("È", "E"),
    # ê
    ("ể", "ễ"), ("ế", "ệ"), ("ề", "ê"),
    ("Ể", "Ễ"), ("Ế", "Ệ"), ("Ề", "Ê"),
    # i
    ("ỉ", "ĩ"), ("í", "ị"), ("ì", "i"),
    ("Ỉ", "Ĩ"), ("Í", "Ị"), ("Ì", "I"),
    # o
    ("ỏ", "õ"), ("ó", "ọ"), ("ò", "o"),
    ("Ỏ", "Õ"), ("Ó", "Ọ"), ("Ò", "O"),
    # ô
    ("ổ", "ỗ"), ("ố", "ộ"), ("ồ", "ô"),
    ("Ổ", "Ỗ"), ("Ố", "Ộ"), ("Ồ", "Ô"),
    # ơ
    ("ở", "ỡ"), ("ớ", "ợ"), ("ờ", "ơ"),
    ("Ở", "Ỡ"), ("Ớ", "Ợ"), ("Ờ", "Ơ"),
    # u
    ("ủ", "ũ"), ("ú", "ụ"), ("ù", "u"),
    ("Ủ", "Ũ"), ("Ú", "Ụ"), ("Ù", "U"),
    # ư
    ("ử", "ữ"), ("ứ", "ự"), ("ừ", "ư"),
    ("Ử", "Ữ"), ("Ứ", "Ự"), ("Ừ", "Ư"),
    # y
    ("ỷ", "ỹ"), ("ý", "ỵ"), ("ỳ", "y"),
    ("Ỷ", "Ỹ"), ("Ý", "Ỵ"), ("Ỳ", "Y"),
)

_TONE_SWAP_MAP: Dict[str, str] = {}
for _a, _b in _TONE_SWAP_GROUPS:
    _TONE_SWAP_MAP[_a] = _b
    _TONE_SWAP_MAP[_b] = _a

# Controlled Vietnamese teencode lexicon (high-frequency functional & social words).
# Kept intentionally compact, transparent, and auditable.
TEENCODE_LEXICON: Dict[str, Tuple[str, ...]] = {
    "không": ("ko", "k", "khum"),
    "được": ("đc", "dc"),
    "người": ("ng", "ngta"),
    "biết": ("bt", "bik"),
    "nhiều": ("nhìu", "nhiu"),
    "nhưng": ("nhg", "nhma"),
    "những": ("nhg", "nhung"),
    "rồi": ("r", "rùi"),
    "vậy": ("z", "v"),
    "gì": ("j", "zi"),
    "phải": ("pk", "fai"),
    "mình": ("mk", "m"),
    "bạn": ("b", "bn"),
    "cũng": ("cx", "cug"),
    "trước": ("trc",),
    "giờ": ("h", "jo"),
    "nói": ("ns",),
    "thôi": ("th", "thui"),
    "quá": ("wa", "qá"),
    "luôn": ("lun",),
    "rất": ("rât", "rat"),
    "với": ("vs", "vơi"),
    "trong": ("trg",),
    "học": ("hc",),
    "việc": ("vc",),
    "chuyện": ("ch", "chyn"),
    "thích": ("thik", "thk"),
    "muốn": ("mún",),
    "buồn": ("bùn",),
    "tuyệt": ("tuyêt",),
}

_WORD_TOKEN_RE = re.compile(r"(\w+|\s+|[^\w\s]+)", re.UNICODE)


def _strip_vietnamese_diacritics(token: str) -> str:
    """Remove all Vietnamese diacritics and convert đ/Đ -> d/D."""
    decomposed = unicodedata.normalize("NFD", token)
    no_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return no_marks.replace("đ", "d").replace("Đ", "D")


def _has_vietnamese_diacritic(token: str) -> bool:
    return _strip_vietnamese_diacritics(token) != token


def _match_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def diacritic_drop(text: str, intensity: float = 1.0, seed: int = 42) -> str:
    """O1: Remove Vietnamese diacritics on a fraction ``intensity`` of accented tokens."""
    if not 0.0 <= intensity <= 1.0:
        raise ValueError("intensity must be in [0.0, 1.0]")
    if intensity == 0.0:
        return text

    rng = random.Random(seed)
    tokens = _WORD_TOKEN_RE.findall(unicodedata.normalize("NFC", text))
    out: List[str] = []
    for tok in tokens:
        if tok.isalpha() and _has_vietnamese_diacritic(tok) and rng.random() < intensity:
            out.append(_strip_vietnamese_diacritics(tok))
        else:
            out.append(tok)
    return "".join(out)


def tone_noise(text: str, intensity: float = 0.3, seed: int = 42) -> str:
    """O2: Perturb Vietnamese tone marks (e.g., hỏi<->ngã, sắc<->nặng) at token level."""
    if not 0.0 <= intensity <= 1.0:
        raise ValueError("intensity must be in [0.0, 1.0]")
    if intensity == 0.0:
        return text

    rng = random.Random(seed)
    tokens = _WORD_TOKEN_RE.findall(unicodedata.normalize("NFC", text))
    out: List[str] = []
    for tok in tokens:
        if tok.isalpha():
            swappable_indices = [i for i, ch in enumerate(tok) if ch in _TONE_SWAP_MAP]
            if swappable_indices and rng.random() < intensity:
                idx = rng.choice(swappable_indices)
                chars = list(tok)
                chars[idx] = _TONE_SWAP_MAP[chars[idx]]
                out.append("".join(chars))
                continue
        out.append(tok)
    return "".join(out)


def unicode_nfd(text: str, intensity: float = 1.0, seed: int = 42) -> str:
    """O3: Convert NFC syllables to decomposed NFD representation on fraction ``intensity``."""
    if not 0.0 <= intensity <= 1.0:
        raise ValueError("intensity must be in [0.0, 1.0]")
    if intensity == 0.0:
        return unicodedata.normalize("NFC", text)
    if intensity == 1.0:
        return unicodedata.normalize("NFD", text)

    rng = random.Random(seed)
    tokens = _WORD_TOKEN_RE.findall(unicodedata.normalize("NFC", text))
    out: List[str] = []
    for tok in tokens:
        if tok.isalpha() and _has_vietnamese_diacritic(tok) and rng.random() < intensity:
            out.append(unicodedata.normalize("NFD", tok))
        else:
            out.append(tok)
    return "".join(out)


def spacing_noise(text: str, intensity: float = 0.2, seed: int = 42) -> str:
    """O4: Perturb inter-syllable spacing (double space, space removal, or ZWSP)."""
    if not 0.0 <= intensity <= 1.0:
        raise ValueError("intensity must be in [0.0, 1.0]")
    if intensity == 0.0:
        return text

    rng = random.Random(seed)
    tokens = _WORD_TOKEN_RE.findall(text)
    out: List[str] = []
    for i, tok in enumerate(tokens):
        if tok == " " and i > 0 and i + 1 < len(tokens):
            if tokens[i - 1].isalpha() and tokens[i + 1].isalpha() and rng.random() < intensity:
                mode = rng.choice(("double", "merge", "zwsp"))
                if mode == "double":
                    out.append("  ")
                elif mode == "merge":
                    out.append("")
                else:
                    out.append(" \u200b")
                continue
        out.append(tok)
    return "".join(out)


def teencode(text: str, intensity: float = 0.5, seed: int = 42) -> str:
    """O5: Apply controlled Vietnamese teencode substitutions from ``TEENCODE_LEXICON``."""
    if not 0.0 <= intensity <= 1.0:
        raise ValueError("intensity must be in [0.0, 1.0]")
    if intensity == 0.0:
        return text

    rng = random.Random(seed)
    tokens = _WORD_TOKEN_RE.findall(unicodedata.normalize("NFC", text))
    out: List[str] = []
    for tok in tokens:
        lower = tok.lower()
        if lower in TEENCODE_LEXICON and rng.random() < intensity:
            repl = rng.choice(TEENCODE_LEXICON[lower])
            out.append(_match_case(tok, repl))
        else:
            out.append(tok)
    return "".join(out)


def canonicalize_vietnamese(text: str) -> str:
    """Lightweight Mitigation M1: NFC normalize, remove zero-width chars, collapse spaces."""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\u200b", "").replace("\ufeff", "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


ORTHOGRAPHIC_TRANSFORMS: Dict[str, Callable[[str, float, int], str]] = {
    "diacritic_drop": diacritic_drop,
    "tone_noise": tone_noise,
    "unicode_nfd": unicode_nfd,
    "spacing_noise": spacing_noise,
    "teencode": teencode,
}


def apply_orthographic_transform(
    text: str,
    name: str,
    intensity: float = 1.0,
    seed: int = 42,
) -> str:
    """Dispatch a named Vietnamese orthographic transformation."""
    if name not in ORTHOGRAPHIC_TRANSFORMS:
        supported = ", ".join(sorted(ORTHOGRAPHIC_TRANSFORMS))
        raise KeyError(f"Unknown orthographic transform '{name}'. Supported: {supported}")
    return ORTHOGRAPHIC_TRANSFORMS[name](text, intensity=intensity, seed=seed)
