"""
Dataset Documentation Module, Perceptual Deduplication & Leakage-Free Splitter.

Covers verified public datasets for multi-label image forensics:
- FaceForensics++ (c23/c40)
- Celeb-DF (v2)
- CASIA v2.0 (with corrected ground-truth masks)
- GenImage (curated multi-generator diffusion subset)
- CIFAKE (baseline sanity-check only)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DatasetRecord:
    name: str
    source_url: str
    verified_size: str
    classes: List[str]
    license_info: str
    preprocessing: str
    limitations: str
    training_use: str


DATASET_REGISTRY: List[DatasetRecord] = [
    DatasetRecord(
        name="FaceForensics++ (c23 / c40)",
        source_url="https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md",
        verified_size="1,000 original videos (~10 GB at c23, ~2 GB at c40; avoid ~500 GB raw)",
        classes=["original", "face_swapped", "manipulated"],
        license_info="FaceForensics non-commercial research license (request form required)",
        preprocessing="Extract 10-20 frames/video, detect & align faces (224x224), split strictly by video ID.",
        limitations="Predominantly frontal YouTube faces; older swap methods degrade on unseen generators.",
        training_use="Primary training & validation set for the Face-Crop Deepfake CNN branch.",
    ),
    DatasetRecord(
        name="Celeb-DF (v2)",
        source_url="https://arxiv.org/abs/1909.12962",
        verified_size="590 real YouTube videos + 5,639 DeepFake videos (>2M frames)",
        classes=["original", "face_swapped", "manipulated"],
        license_info="Academic research use via GitHub request form",
        preprocessing="Sample 10 frames/video with face alignment; keep entirely held-out for evaluation.",
        limitations="Demographic skew (88.1% Caucasian in real subset); celebrity interview lighting.",
        training_use="Unseen cross-dataset benchmark for testing generalization (never mix into train).",
    ),
    DatasetRecord(
        name="CASIA v2.0 Image Tampering Dataset",
        source_url="https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-detection-dataset",
        verified_size="7,491 authentic + 5,123 tampered images (splicing, copy-move, removal)",
        classes=["original", "manipulated"],
        license_info="Academic benchmark (Kaggle mirror + SunnyHaze corrected ground-truth masks)",
        preprocessing="Validate corrupt TIFF/JPEG files, pair with corrected binary masks, group by source stem.",
        limitations="Older camera sensors and lower resolutions; does not include modern diffusion inpainting.",
        training_use="Primary training & validation set for splicing/compositing manipulation detection.",
    ),
    DatasetRecord(
        name="GenImage (Stratified Subset)",
        source_url="https://github.com/GenImage-Dataset/GenImage",
        verified_size=">1M real/fake pairs across 8 generators (Midjourney, Stable Diffusion, ADM, GLIDE, BigGAN)",
        classes=["original", "ai_generated"],
        license_info="Academic benchmark (GitHub release)",
        preprocessing="Sample balanced stratified subset (e.g., 10k-20k pairs across 2-3 generators) for free T4.",
        limitations="JPEG vs PNG format bias between real ImageNet and synthetic outputs must be neutralized via re-compression.",
        training_use="Primary training & cross-generator validation for the AI-Generated Detection branch.",
    ),
    DatasetRecord(
        name="CIFAKE",
        source_url="https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images",
        verified_size="120,000 images (60,000 real CIFAR-10 + 60,000 Stable Diffusion, 110 MB, 32x32 px)",
        classes=["original", "ai_generated"],
        license_info="Public Kaggle dataset (Bird & Lotfi, IEEE Access 2024)",
        preprocessing="Use only for fast Stage 3 pipeline smoke-testing; do not deploy weights trained only on 32x32.",
        limitations="Tiny 32x32 resolution fails to generalize to smartphone or high-resolution web photos.",
        training_use="Rapid baseline pipeline verification only.",
    ),
]


def export_dataset_documentation(output_path: str | Path) -> None:
    """Write structured dataset documentation JSON for backend API and thesis reporting."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(rec) for rec in DATASET_REGISTRY]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def compute_dhash(image_path: str | Path, hash_size: int = 8) -> str:
    """Compute a 64-bit difference perceptual hash (dHash) for near-duplicate detection."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def deduplicate_manifest(rows: List[Dict]) -> Tuple[List[Dict], int]:
    """Remove exact/perceptual duplicate images using dHash before dataset splitting."""
    seen: set[str] = set()
    cleaned: List[Dict] = []
    removed = 0
    for row in rows:
        h = row.get("dhash") or compute_dhash(row["path"])
        if h in seen:
            removed += 1
            continue
        seen.add(h)
        row_copy = dict(row)
        row_copy["dhash"] = h
        cleaned.append(row_copy)
    return cleaned, removed


def leakage_free_group_split(
    rows: List[Dict],
    group_key: str = "source_group",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Dict]]:
    """
    Split dataset strictly by `source_group` (e.g., video_id, subject_id, or original stem)
    so frames/edits from the same source NEVER leak across train, validation, and test sets.
    """
    rng = np.random.default_rng(seed)
    groups: Dict[str, List[Dict]] = {}
    for row in rows:
        gid = str(row.get(group_key) or hashlib.sha1(str(row["path"]).encode()).hexdigest()[:12])
        groups.setdefault(gid, []).append(row)

    group_ids = list(groups.keys())
    rng.shuffle(group_ids)

    n = len(group_ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_ids = set(group_ids[:n_train])
    val_ids = set(group_ids[n_train : n_train + n_val])

    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for gid, items in groups.items():
        if gid in train_ids:
            splits["train"].extend(items)
        elif gid in val_ids:
            splits["val"].extend(items)
        else:
            splits["test"].extend(items)
    return splits


if __name__ == "__main__":
    export_dataset_documentation("docs/dataset_documentation.json")
    print(f"Exported {len(DATASET_REGISTRY)} verified dataset records.")
