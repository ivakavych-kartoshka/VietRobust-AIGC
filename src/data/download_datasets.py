"""Download FAIDSet (Hugging Face) and ViDetect (GitHub) directly to D: drive.

All Hugging Face caches are redirected to ``<project_root>/.cache/huggingface``
so that C: drive storage is not consumed.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache" / "huggingface"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def setup_d_drive_cache() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Keep default HF auth token while storing all downloads on D: drive
    os.environ["HF_DATASETS_CACHE"] = str(CACHE_DIR / "datasets")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "hub")
    os.environ["HF_HUB_CACHE"] = str(CACHE_DIR / "hub")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


def download_faidset() -> Path:
    setup_d_drive_cache()
    from huggingface_hub import list_repo_files, snapshot_download

    target_dir = RAW_DIR / "FAIDSet"
    target_dir.mkdir(parents=True, exist_ok=True)

    all_files = list(list_repo_files("ngocminhta/FAIDSet", repo_type="dataset"))
    root_jsonl = [f for f in all_files if "/" not in f and f.endswith(".jsonl")]
    allow_patterns = root_jsonl + ["README.md"] if root_jsonl else ["*.jsonl", "README.md"]

    print(f"[FAIDSet] Downloading {allow_patterns} -> {target_dir}")
    snapshot_download(
        repo_id="ngocminhta/FAIDSet",
        repo_type="dataset",
        local_dir=str(target_dir),
        allow_patterns=allow_patterns,
        cache_dir=str(CACHE_DIR / "hub"),
    )
    print(f"[FAIDSet] Done -> {target_dir}")
    return target_dir


def download_videtect() -> Path:
    target_dir = RAW_DIR / "ViDetect-Dataset"
    if (target_dir / ".git").exists():
        print(f"[ViDetect] Already cloned at {target_dir}")
        return target_dir

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[ViDetect] Cloning DanQuang/ViDetect-Dataset -> {target_dir}")
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/DanQuang/ViDetect-Dataset.git",
            str(target_dir),
        ],
        check=True,
    )
    print(f"[ViDetect] Done -> {target_dir}")
    return target_dir


def main() -> None:
    download_faidset()
    download_videtect()


if __name__ == "__main__":
    main()
