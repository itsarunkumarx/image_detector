"""
Multi-Label Image Forensics & Face Manipulation PyTorch Architecture.

Replaces naive 4-class mutually exclusive softmax with independent sigmoid heads:
  - head[0]: p_ai_generated   (synthetic / diffusion / GAN generation)
  - head[1]: p_face_swapped   (identity swap / facial reenactment)
  - head[2]: p_manipulated    (splicing, copy-move, compositing, or face-swap edit)

Authenticity score is derived consistently from calibrated complement probabilities:
  p_original = (1 - p_ai_generated) * (1 - p_face_swapped) * (1 - p_manipulated)

Supports temperature-scaling calibration on a held-out validation set.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torchvision.models as tv_models


class MultiLabelForensicNet(nn.Module):
    """
    EfficientNet-B0/B2 backbone with multi-label binary logits for overlapping
    manipulation categories. Supports native Grad-CAM on `backbone.features[-1]`.
    """

    LABEL_NAMES = ("ai_generated", "face_swapped", "manipulated")

    def __init__(
        self,
        arch: str = "efficientnet_b0",
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.arch = arch
        if arch == "efficientnet_b0":
            weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.backbone = tv_models.efficientnet_b0(weights=weights)
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        elif arch == "efficientnet_b2":
            weights = tv_models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
            self.backbone = tv_models.efficientnet_b2(weights=weights)
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        elif arch == "resnet50":
            weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
            self.backbone = tv_models.resnet50(weights=weights)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            raise ValueError(f"Unsupported architecture: {arch}")

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(256, len(self.LABEL_NAMES)),
        )
        # Learnable per-head temperature for post-hoc validation calibration
        self.temperature = nn.Parameter(torch.ones(len(self.LABEL_NAMES)))

    def target_gradcam_layer(self) -> nn.Module:
        """Return the final convolutional layer suitable for Grad-CAM."""
        if self.arch.startswith("efficientnet"):
            return self.backbone.features[-1]
        return self.backbone.layer4[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

    def predict_calibrated(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.forward(x)
        scaled = logits / self.temperature.clamp(min=0.25, max=10.0)
        probs = torch.sigmoid(scaled)
        p_ai = probs[:, 0]
        p_swap = probs[:, 1]
        p_manip = probs[:, 2]
        p_orig = (1.0 - p_ai) * (1.0 - p_swap) * (1.0 - p_manip)
        return {
            "original": p_orig,
            "ai_generated": p_ai,
            "face_swapped": p_swap,
            "manipulated": p_manip,
            "logits": logits,
        }


def calibrate_temperature(
    model: MultiLabelForensicNet,
    val_logits: torch.Tensor,
    val_targets: torch.Tensor,
    max_iter: int = 100,
) -> torch.Tensor:
    """
    Fit per-head temperature scaling on held-out validation logits using L-BFGS
    to minimize Binary Cross-Entropy (improves ECE / reliability).
    """
    temp = nn.Parameter(torch.ones(val_logits.shape[1], device=val_logits.device))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.LBFGS([temp], lr=0.05, max_iter=max_iter)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(val_logits / temp.clamp(min=0.25, max=10.0), val_targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        model.temperature.copy_(temp.clamp(min=0.25, max=10.0))
    return model.temperature.detach().clone()


def load_checkpoint(
    checkpoint_path: str,
    device: Optional[str] = None,
) -> MultiLabelForensicNet:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(checkpoint_path, map_location=dev)
    arch = ckpt.get("arch", "efficientnet_b0")
    model = MultiLabelForensicNet(arch=arch, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    model.eval()
    return model
