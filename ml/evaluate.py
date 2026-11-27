"""
Rigorous Evaluation & Robustness Benchmark Suite.

Computes per-class Accuracy, Precision, Recall, F1, ROC-AUC, FPR, FNR, and
Confusion Matrix on clean test data AND degraded stress tests:
  - JPEG compression (Q70, Q50)
  - Low-resolution downscale (128px)
  - Center crop (75%)
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torchvision import transforms

from ml.models import MultiLabelForensicNet, load_checkpoint


def jpeg_degrade(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def low_res_degrade(img: Image.Image, size: int = 128) -> Image.Image:
    w, h = img.size
    return img.resize((size, size), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)


def center_crop_degrade(img: Image.Image, ratio: float = 0.75) -> Image.Image:
    w, h = img.size
    nw, nh = int(w * ratio), int(h * ratio)
    left, top = (w - nw) // 2, (h - nh) // 2
    return img.crop((left, top, left + nw, top + nh))


DEGRADATIONS: Dict[str, Callable[[Image.Image], Image.Image]] = {
    "clean": lambda im: im,
    "jpeg_q70": lambda im: jpeg_degrade(im, 70),
    "jpeg_q50": lambda im: jpeg_degrade(im, 50),
    "low_res_128": lambda im: low_res_degrade(im, 128),
    "center_crop_75": lambda im: center_crop_degrade(im, 0.75),
}


def evaluate_split(
    model: MultiLabelForensicNet,
    rows: List[Dict],
    image_size: int,
    degrade_fn: Callable[[Image.Image], Image.Image],
    threshold: float = 0.5,
) -> Dict:
    device = next(model.parameters()).device
    tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    y_true, y_prob = [], []
    with torch.no_grad():
        for row in rows:
            with Image.open(row["path"]) as im:
                rgb = degrade_fn(im.convert("RGB"))
            x = tf(rgb).unsqueeze(0).to(device)
            out = model.predict_calibrated(x)
            y_prob.append([
                float(out["ai_generated"][0]),
                float(out["face_swapped"][0]),
                float(out["manipulated"][0]),
            ])
            y_true.append([
                int(row.get("ai_generated", 0)),
                int(row.get("face_swapped", 0)),
                int(row.get("manipulated", 0)),
            ])

    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    metrics = {}
    for idx, name in enumerate(MultiLabelForensicNet.LABEL_NAMES):
        yt = y_true_arr[:, idx]
        yp = y_pred_arr[:, idx]
        ys = y_prob_arr[:, idx]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        auc = float(roc_auc_score(yt, ys)) if len(np.unique(yt)) > 1 else None
        metrics[name] = {
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
            "roc_auc": round(auc, 4) if auc is not None else None,
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate forensic model & robustness")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--splits", type=str, required=True)
    parser.add_argument("--output", type=str, default="weights/evaluation_report.json")
    args = parser.parse_args()

    model = load_checkpoint(args.checkpoint)
    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    test_rows = splits["test"]
    results = {}
    for cond_name, fn in DEGRADATIONS.items():
        results[cond_name] = evaluate_split(model, test_rows, 224, fn)
        print(f"Evaluated condition: {cond_name}")

    Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved evaluation report -> {args.output}")
