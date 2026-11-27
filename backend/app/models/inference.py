"""
Three-Tier Multi-Label Inference Engine for Veritas Image Forensics.

Tier 1 ("pytorch_multilabel_cnn"):
  Active when PyTorch is installed AND your custom-trained checkpoint exists at
  `WEIGHTS_PATH` (default: `weights/forensic_multilabel.pt`). Runs calibrated
  EfficientNet/ResNet inference + native PyTorch Grad-CAM.

Tier 2 ("huggingface_pretrained_ensemble"):
  Active automatically when `transformers` + `torch` are installed (and
  `ENABLE_HF_MODELS=1`, default on). Loads real open-source pretrained detectors:
    - AI vs Deepfake vs Real: prithivMLmods/AI-vs-Deepfake-vs-Real
    - Modern Diffusion AI:    Organika/sdxl-detector
    - Face Deepfake Crop:     prithivMLmods/Deep-Fake-Detector-v2-Model
  Combines their calibrated probabilities with classical ELA/noise/C2PA signals.

Tier 3 ("forensic_signal_fusion"):
  Deterministic offline fallback when PyTorch/Transformers are not installed.
  Transparently discloses its mode—never fabricates neural network predictions.
"""

from __future__ import annotations

import base64
import io
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image


MODEL_VERSION = "1.2.0"
DEFAULT_WEIGHTS_PATH = Path(os.getenv("WEIGHTS_PATH", "weights/forensic_multilabel.pt"))

HF_TRI_MODEL = os.getenv("HF_TRI_MODEL", "prithivMLmods/AI-vs-Deepfake-vs-Real")
HF_AI_MODEL = os.getenv("HF_AI_MODEL", "Organika/sdxl-detector")
HF_DEEPFAKE_MODEL = os.getenv("HF_DEEPFAKE_MODEL", "prithivMLmods/Deep-Fake-Detector-v2-Model")


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 20.0), -20.0)))


def _choose_verdict(
    p_orig: float,
    p_ai: float,
    p_swap: float,
    p_manip: float,
    uncertainty: float,
    quality_tier: str,
) -> str:
    if quality_tier == "insufficient" or uncertainty >= 0.58:
        return "Inconclusive / insufficient evidence"

    flagged = []
    if p_ai >= 0.55:
        flagged.append("ai")
    if p_swap >= 0.55:
        flagged.append("swap")
    if p_manip >= 0.55:
        flagged.append("manip")

    if len(flagged) >= 2 and not (set(flagged) == {"swap", "manip"} and p_swap > p_manip + 0.12):
        return "Multiple manipulation signals"
    if p_swap >= 0.55 and p_swap >= p_ai:
        return "Suspected face swap"
    if p_ai >= 0.55:
        return "Likely AI-generated"
    if p_manip >= 0.55:
        return "Suspected manipulation"
    if p_orig >= 0.55:
        return "Likely original"
    return "Inconclusive / insufficient evidence"


class ForensicInferenceService:
    def __init__(self, weights_path: Path = DEFAULT_WEIGHTS_PATH) -> None:
        self.weights_path = weights_path
        self.torch_model = None
        self.gradcam = None
        self.hf_pipes: Dict[str, Any] = {}
        self.inference_mode = "forensic_signal_fusion"

        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip()

        self._try_load_pytorch()
        if self.torch_model is None and self.gemini_api_key:
            self.inference_mode = "hybrid_vision_llm_forensics"
        elif self.torch_model is None and os.getenv("ENABLE_HF_MODELS", "1") == "1":
            self._try_load_hf_ensemble()

    def _try_load_pytorch(self) -> None:
        if not self.weights_path.exists():
            return
        try:
            import torch  # noqa: F401
            from ml.gradcam import ForensicGradCAM
            from ml.models import load_checkpoint

            self.torch_model = load_checkpoint(str(self.weights_path))
            self.gradcam = ForensicGradCAM(self.torch_model)
            self.inference_mode = "pytorch_multilabel_cnn"
        except Exception:
            self.torch_model = None
            self.gradcam = None

    def _try_load_hf_ensemble(self) -> None:
        try:
            import torch
            from transformers import pipeline

            device = 0 if torch.cuda.is_available() else -1
            self.hf_pipes["tri"] = pipeline("image-classification", model=HF_TRI_MODEL, device=device)
            self.hf_pipes["ai"] = pipeline("image-classification", model=HF_AI_MODEL, device=device)
            self.hf_pipes["deepfake"] = pipeline("image-classification", model=HF_DEEPFAKE_MODEL, device=device)
            self.inference_mode = "huggingface_pretrained_ensemble"
        except Exception:
            self.hf_pipes = {}

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model_version": MODEL_VERSION,
            "inference_mode": self.inference_mode,
            "weights_loaded": self.torch_model is not None or bool(self.hf_pipes),
            "weights_path": str(self.weights_path),
            "hf_models": [HF_TRI_MODEL, HF_AI_MODEL, HF_DEEPFAKE_MODEL] if self.hf_pipes else [],
            "categories": ["original", "ai_generated", "face_swapped", "manipulated"],
            "overlapping_taxonomy": True,
            "explainability": (
                "PyTorch Grad-CAM + ELA + Noise Residual + 2D FFT"
                if self.torch_model is not None
                else (
                    "Pretrained ViT Ensemble (AI + Deepfake + Real) + ELA + Noise Residual + 2D FFT"
                    if self.hf_pipes
                    else "Offline Forensic Signal Fusion (install torch+transformers for pretrained HF models, or train ml/veritas_train_kaggle_colab.ipynb)"
                )
            ),
        }

    def predict(self, pil_img: Image.Image, forensic_results: Dict[str, Any]) -> Dict[str, Any]:
        if self.torch_model is not None:
            return self._predict_pytorch(pil_img, forensic_results)
        if self.gemini_api_key:
            try:
                return self._predict_gemini_vision(pil_img, forensic_results)
            except Exception:
                pass
        if self.hf_pipes:
            return self._predict_hf_ensemble(pil_img, forensic_results)
        return self._predict_forensic_fusion(forensic_results)

    def _predict_gemini_vision(self, pil_img: Image.Image, forensic_results: Dict[str, Any]) -> Dict[str, Any]:
        import json
        import httpx

        rgb = pil_img.convert("RGB")
        rgb.thumbnail((768, 768))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

        meta = forensic_results["metadata"]
        qual = forensic_results["quality"]
        prompt = (
            "You are an objective digital image forensics analyst. Inspect this image for: "
            "original (authentic camera photo; normal bokeh/compression/missing EXIF are NOT tampering), "
            "ai_generated (diffusion/GAN artifacts), face_swapped (facial identity replacement/blending seam ONLY), "
            "and non_face_edits (background/object/text splicing outside a face swap). "
            "Do not assume malicious intent or identify any person. "
            f"Measured metadata: width={qual['width']}, height={qual['height']}, EXIF={meta['has_exif']}, C2PA={meta['c2pa_marker_detected']}. "
            'Return ONLY valid JSON: {"original": 0.0-1.0, "ai_generated": 0.0-1.0, "face_swapped": 0.0-1.0, '
            '"has_separate_non_face_edit": true/false, "non_face_edits": 0.0-1.0, '
            '"uncertainty": 0.0-1.0, "verdict": "Likely original|Likely AI-generated|Suspected face swap|Suspected manipulation|Multiple manipulation signals|Inconclusive / insufficient evidence", '
            '"reasoning": ["obs 1", "obs 2", "obs 3"]}'
        )

        candidates = list(dict.fromkeys([self.gemini_model, "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]))
        parsed = None
        used_model = self.gemini_model
        with httpx.Client(timeout=20.0) as client:
            for m in candidates:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
                resp = client.post(
                    url,
                    headers={"x-goog-api-key": self.gemini_api_key, "Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": prompt}, {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}}]}],
                        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
                    },
                )
                if resp.status_code == 200:
                    raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
                    used_model = m
                    break
        if not parsed:
            raise RuntimeError("Gemini Vision API request failed across all candidate models.")

        clamp = lambda v: max(0.0, min(1.0, float(v)))
        out = self._format_output(
            p_orig=clamp(parsed.get("original", 0.5)),
            p_ai=clamp(parsed.get("ai_generated", 0.1)),
            p_swap=clamp(parsed.get("face_swapped", 0.05)),
            p_manip=min(clamp(parsed.get("non_face_edits", parsed.get("manipulated", 0.1))), 0.25 if (clamp(parsed.get("face_swapped", 0.0)) >= 0.55 and parsed.get("has_separate_non_face_edit") is False) else 1.0),
            forensic_results=forensic_results,
            gradcam_b64=None,
            mode=f"hybrid_vision_llm ({used_model})",
        )
        if parsed.get("verdict"):
            out["verdict"] = str(parsed["verdict"])
        if isinstance(parsed.get("reasoning"), list):
            out["reasoning"] = [f"[Vision Analysis] {r}" for r in parsed["reasoning"]] + out["reasoning"][:2]
        return out

    def _predict_hf_ensemble(self, pil_img: Image.Image, forensic_results: Dict[str, Any]) -> Dict[str, Any]:
        rgb = pil_img.convert("RGB")
        tri_out = {x["label"].lower(): float(x["score"]) for x in self.hf_pipes["tri"](rgb)}
        ai_out = {x["label"].lower(): float(x["score"]) for x in self.hf_pipes["ai"](rgb)}

        # Extract AI-generated probability from both tri-class & SDXL detector
        p_ai_tri = max(tri_out.get("artificial", 0.0), tri_out.get("ai", 0.0))
        p_ai_sdxl = max(ai_out.get("artificial", 0.0), ai_out.get("ai", 0.0), ai_out.get("fake", 0.0))
        p_ai = round(0.55 * p_ai_sdxl + 0.45 * p_ai_tri, 4)

        # Face-swap probability: run dedicated deepfake detector on largest detected face crop if present
        faces = forensic_results["face_analysis"]["faces"]
        if faces:
            x, y, w, h = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])["bbox"]
            pad = int(0.25 * max(w, h))
            crop = rgb.crop((max(0, x - pad), max(0, y - pad), min(rgb.width, x + w + pad), min(rgb.height, y + h + pad)))
            df_out = {o["label"].lower(): float(o["score"]) for o in self.hf_pipes["deepfake"](crop)}
            p_df_crop = max(df_out.get("deepfake", 0.0), df_out.get("fake", 0.0))
            p_df_tri = tri_out.get("deepfake", 0.0)
            p_swap = round(0.65 * p_df_crop + 0.35 * p_df_tri, 4)
        else:
            p_swap = round(min(tri_out.get("deepfake", 0.0) * 0.25, 0.15), 4)

        # Manipulation combines splicing ELA/noise cues + overlapping face-swap signal
        ela = forensic_results["ela"]
        noise = forensic_results["noise"]
        meta = forensic_results["metadata"]
        manip_cue = _sigmoid(
            -2.10
            + 1.60 * max(ela.get("peak_to_median_ratio", 1.0) - 1.55, 0.0)
            + 2.40 * max(ela["regional_inconsistency_cv"] - 0.30, 0.0)
            + (1.45 if meta["detected_edit_software_hints"] else 0.0)
            - (0.50 if meta["has_camera_exif"] else 0.0)
        )
        p_manip = round(max(manip_cue, p_swap * 0.90), 4)
        p_orig = round(max(0.01, min(0.99, (1.0 - p_ai) * (1.0 - p_swap) * (1.0 - p_manip))), 4)

        return self._format_output(
            p_orig=p_orig,
            p_ai=p_ai,
            p_swap=p_swap,
            p_manip=p_manip,
            forensic_results=forensic_results,
            gradcam_b64=None,
            mode="huggingface_pretrained_ensemble",
        )

    def _predict_pytorch(self, pil_img: Image.Image, forensic_results: Dict[str, Any]) -> Dict[str, Any]:
        import torch
        from torchvision import transforms

        device = next(self.torch_model.parameters()).device
        tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        rgb = pil_img.convert("RGB")
        x = tf(rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            out = self.torch_model.predict_calibrated(x)

        p_orig = float(out["original"][0])
        p_ai = float(out["ai_generated"][0])
        p_swap = float(out["face_swapped"][0])
        p_manip = float(out["manipulated"][0])

        if forensic_results["face_analysis"]["faces_detected"] == 0:
            p_swap = min(p_swap, 0.15)

        gradcam_b64: Optional[str] = None
        if self.gradcam is not None:
            head_scores = [p_ai, p_swap, p_manip]
            top_idx = int(np.argmax(head_scores))
            _, overlay = self.gradcam.generate(x, top_idx, np.asarray(rgb, dtype=np.uint8))
            buf = io.BytesIO()
            Image.fromarray(overlay).save(buf, format="PNG")
            gradcam_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return self._format_output(
            p_orig=p_orig,
            p_ai=p_ai,
            p_swap=p_swap,
            p_manip=p_manip,
            forensic_results=forensic_results,
            gradcam_b64=gradcam_b64,
            mode="pytorch_multilabel_cnn",
        )

    def _predict_forensic_fusion(self, forensic_results: Dict[str, Any]) -> Dict[str, Any]:
        meta = forensic_results["metadata"]
        ela = forensic_results["ela"]
        fft = forensic_results["fft"]
        noise = forensic_results["noise"]
        faces = forensic_results["face_analysis"]

        # Guard against WhatsApp/social-media heavy JPEG re-compression (mean ELA < 1.0 blows up CV/ratios)
        ela_scale = min(1.0, ela["mean_error_level"] / 1.5)
        ela_peak_excess = max(ela.get("peak_to_median_ratio", 1.0) - 1.35, 0.0) * ela_scale
        ela_cv_excess = max(ela["regional_inconsistency_cv"] - 0.22, 0.0) * ela_scale
        noise_scale = min(1.0, noise["mean_residual_noise"] / 1.2)
        noise_cv_excess = max(noise["regional_noise_inconsistency"] - 0.25, 0.0) * noise_scale

        manip_logit = (
            -2.15
            + 1.75 * ela_peak_excess
            + 2.80 * ela_cv_excess
            + 2.20 * noise_cv_excess
            + (1.65 if meta["detected_edit_software_hints"] else 0.0)
            - (0.50 if meta["has_camera_exif"] else 0.0)
        )
        p_manip = _sigmoid(manip_logit)

        fft_rolloff = max(0.68 - fft["high_to_low_ratio"], 0.0)
        ai_logit = (
            -1.85
            + 3.00 * fft_rolloff
            + (2.80 if meta["detected_ai_software_hints"] else 0.0)
            - (0.85 if meta["has_camera_exif"] else 0.0)
        )
        p_ai = _sigmoid(ai_logit)

        if faces["faces_detected"] > 0:
            swap_logit = (
                -2.20
                + 3.40 * max(faces["max_boundary_mismatch"] - 0.32, 0.0)
                + 0.55 * ela_peak_excess
            )
            p_swap = _sigmoid(swap_logit)
        else:
            p_swap = 0.04

        p_orig = max(0.01, min(0.99, (1.0 - p_ai) * (1.0 - p_swap) * (1.0 - p_manip)))

        return self._format_output(
            p_orig=p_orig,
            p_ai=p_ai,
            p_swap=p_swap,
            p_manip=p_manip,
            forensic_results=forensic_results,
            gradcam_b64=None,
            mode="forensic_signal_fusion",
        )

    def _format_output(
        self,
        p_orig: float,
        p_ai: float,
        p_swap: float,
        p_manip: float,
        forensic_results: Dict[str, Any],
        gradcam_b64: Optional[str],
        mode: str,
    ) -> Dict[str, Any]:
        quality = forensic_results["quality"]
        meta = forensic_results["metadata"]

        entropies = []
        for p in (p_ai, p_swap, p_manip):
            pc = min(max(p, 1e-4), 1.0 - 1e-4)
            entropies.append(-(pc * math.log2(pc) + (1 - pc) * math.log2(1 - pc)))
        base_uncertainty = float(np.mean(entropies)) * 0.42
        if quality["quality_tier"] == "degraded":
            base_uncertainty += 0.16
        elif quality["quality_tier"] == "insufficient":
            base_uncertainty += 0.34
        if mode == "forensic_signal_fusion":
            base_uncertainty += 0.08
        uncertainty = round(min(base_uncertainty, 0.95), 3)

        verdict = _choose_verdict(p_orig, p_ai, p_swap, p_manip, uncertainty, quality["quality_tier"])

        scores = {
            "original": round(p_orig, 4),
            "ai_generated": round(p_ai, 4),
            "face_swapped": round(p_swap, 4),
            "manipulated": round(p_manip, 4),
        }
        predicted_category = max(scores, key=scores.get)

        reasoning: List[str] = []
        if mode == "huggingface_pretrained_ensemble":
            reasoning.append(
                f"Pretrained ViT ensemble evaluated whole-image AI synthesis ({HF_AI_MODEL}), "
                f"3-way AI/Deepfake/Real ({HF_TRI_MODEL}), and face-crop deepfake cues ({HF_DEEPFAKE_MODEL})."
            )
        if meta["c2pa_marker_detected"]:
            reasoning.append("C2PA Content Credentials provenance marker detected in file header.")
        if meta["detected_ai_software_hints"]:
            reasoning.append(f"Metadata references AI generation software: {', '.join(meta['detected_ai_software_hints'])}.")
        if meta["detected_edit_software_hints"]:
            reasoning.append(f"Metadata references image editing software: {', '.join(meta['detected_edit_software_hints'])}.")
        reasoning.append(
            f"ELA peak-to-median ratio measured {forensic_results['ela'].get('peak_to_median_ratio', 1.0)}x "
            f"(regional CV {forensic_results['ela']['regional_inconsistency_cv']})."
        )
        reasoning.append(
            f"Noise-floor contrast ratio measured {forensic_results['noise'].get('noise_contrast_ratio', 1.0)}x; "
            f"2D FFT high-to-low ratio measured {forensic_results['fft']['high_to_low_ratio']}."
        )
        if forensic_results["face_analysis"]["faces_detected"] > 0:
            reasoning.append(
                f"Detected {forensic_results['face_analysis']['faces_detected']} frontal face(s); "
                f"max boundary sharpness mismatch = {forensic_results['face_analysis']['max_boundary_mismatch']}."
            )
        else:
            reasoning.append("No frontal faces detected; face-swap probability is suppressed.")

        limitations: List[str] = [
            "Model confidence is a statistical signal, not real-world probability of authenticity or proof of intent.",
            "Heavy social-media re-compression, screenshots, and resizing degrade both CNN and classical forensic traces.",
            "This system does not identify who created or edited an image and cannot establish criminal guilt.",
        ]
        if mode == "forensic_signal_fusion":
            limitations.insert(
                0,
                "Running in offline Forensic Signal Fusion mode (PyTorch/Transformers not installed). "
                "Install `torch` + `transformers` for automatic pretrained Hugging Face ViT detectors, or place `forensic_multilabel.pt` in `backend/weights/`.",
            )

        return {
            "model_version": MODEL_VERSION,
            "inference_mode": mode,
            "predicted_category": predicted_category,
            "verdict": verdict,
            "category_scores": scores,
            "overall_authenticity_score": scores["original"],
            "manipulation_probability": scores["manipulated"],
            "face_swap_probability": scores["face_swapped"],
            "ai_generation_probability": scores["ai_generated"],
            "uncertainty_score": uncertainty,
            "forensic_warnings": quality["warnings"],
            "reasoning": reasoning,
            "limitations": limitations,
            "gradcam_heatmap_b64": gradcam_b64,
        }
