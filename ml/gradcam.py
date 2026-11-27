"""
Genuine Grad-CAM Implementation for PyTorch Forensic CNNs (Selvaraju et al., ICCV 2017).

Computes class-discriminative localization maps directly from target convolutional
layer activations and gradients. Never generates decorative or random heatmaps.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ml.models import MultiLabelForensicNet


class ForensicGradCAM:
    def __init__(self, model: MultiLabelForensicNet) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        target_layer = model.target_gradcam_layer()
        self._fwd_handle = target_layer.register_forward_hook(self._save_activations)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module, _inp, output) -> None:
        self.activations = output.detach()

    def _save_gradients(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_head_idx: int,
        orig_rgb: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute normalized Grad-CAM heatmap [0, 1] and blended RGB overlay.
        """
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        score = logits[0, target_head_idx]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(orig_rgb.shape[0], orig_rgb.shape[1]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        denom = float(cam_np.max() - cam_np.min())
        cam_norm = (cam_np - cam_np.min()) / denom if denom > 1e-8 else np.zeros_like(cam_np)

        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_norm), cv2.COLORMAP_INFERNO)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(orig_rgb, 0.58, heatmap_rgb, 0.42, 0)
        return cam_norm, overlay
