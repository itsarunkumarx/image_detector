"""
End-to-End PyTorch Training Script for Kaggle Notebooks / Google Colab Free T4 GPU.

Usage:
  python ml/train.py --manifest data/manifest.json --arch efficientnet_b0 --epochs 12 --batch-size 32
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.datasets import deduplicate_manifest, leakage_free_group_split
from ml.models import MultiLabelForensicNet, calibrate_temperature


class RandomJPEGCompression:
    """Robustness augmentation: simulate WhatsApp / social-media JPEG re-compression."""

    def __init__(self, quality_range=(45, 95), p: float = 0.5) -> None:
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if np.random.rand() > self.p:
            return img
        q = int(np.random.randint(self.quality_range[0], self.quality_range[1] + 1))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class ForensicImageDataset(Dataset):
    """
    Expects manifest rows with:
      {"path": "...", "source_group": "...", "ai_generated": 0/1, "face_swapped": 0/1, "manipulated": 0/1}
    """

    def __init__(self, rows: List[Dict], image_size: int = 224, is_train: bool = True) -> None:
        self.rows = rows
        if is_train:
            self.tf = transforms.Compose([
                RandomJPEGCompression(quality_range=(50, 95), p=0.5),
                transforms.RandomResizedCrop(image_size, scale=(0.82, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(row["path"]) as im:
            rgb = im.convert("RGB")
        x = self.tf(rgb)
        y = torch.tensor(
            [
                float(row.get("ai_generated", 0)),
                float(row.get("face_swapped", 0)),
                float(row.get("manipulated", 0)),
            ],
            dtype=torch.float32,
        )
        return x, y


def train_model(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    raw_rows = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cleaned_rows, dup_count = deduplicate_manifest(raw_rows)
    print(f"Loaded {len(raw_rows)} rows; removed {dup_count} perceptual duplicates.")

    splits = leakage_free_group_split(cleaned_rows, seed=args.seed)
    print(
        f"Leakage-free splits -> train: {len(splits['train'])}, "
        f"val: {len(splits['val'])}, test: {len(splits['test'])}"
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    train_loader = DataLoader(
        ForensicImageDataset(splits["train"], args.image_size, is_train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        ForensicImageDataset(splits["val"], args.image_size, is_train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )

    model = MultiLabelForensicNet(arch=args.arch, pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_val_loss = float("inf")
    ckpt_path = out_dir / "forensic_multilabel.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * x.size(0)
        scheduler.step()
        train_loss /= max(len(splits["train"]), 1)

        model.eval()
        val_loss = 0.0
        all_logits, all_targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_loss += criterion(logits, y).item() * x.size(0)
                all_logits.append(logits)
                all_targets.append(y)
        val_loss /= max(len(splits["val"]), 1)
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if all_logits:
                val_logits_t = torch.cat(all_logits, dim=0)
                val_targets_t = torch.cat(all_targets, dim=0)
                temps = calibrate_temperature(model, val_logits_t, val_targets_t)
                print(f"  Calibrated temperatures: {temps.cpu().tolist()}")
            torch.save(
                {
                    "arch": args.arch,
                    "image_size": args.image_size,
                    "state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "label_names": MultiLabelForensicNet.LABEL_NAMES,
                },
                ckpt_path,
            )
            print(f"  Saved best checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multi-label image forensics model")
    parser.add_argument("--manifest", type=str, required=True, help="Path to JSON dataset manifest")
    parser.add_argument("--arch", type=str, default="efficientnet_b0", choices=["efficientnet_b0", "efficientnet_b2", "resnet50"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="weights")
    train_model(parser.parse_args())
