"""
Real Digital Image Forensics Engine (Deterministic, Zero Fabricated Signals).

Implements:
1. Error Level Analysis (ELA) + regional inconsistency CV & peak-to-median outlier ratio
2. EXIF Metadata & C2PA Content Credentials (JUMBF) provenance inspection
3. 2D FFT Frequency-Domain Spectrum & high-frequency roll-off analysis
4. Noise Residual (high-pass) block-variance splicing consistency & noise-drop ratio
5. OpenCV Haar Cascade Face Detection & boundary blending consistency check
6. Image Quality, Sharpness & Uncertainty Assessment

Every method explicitly documents what it CAN reveal and what it CANNOT prove.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image


AI_SOFTWARE_HINTS = (
    "stable diffusion",
    "midjourney",
    "dall-e",
    "dalle",
    "comfyui",
    "automatic1111",
    "firefly",
    "imagen",
    "flux",
)

EDIT_SOFTWARE_HINTS = (
    "photoshop",
    "gimp",
    "lightroom",
    "snapseed",
    "picsart",
    "canva",
    "pixelmator",
    "affinity",
)


def _encode_png_b64(rgb_img: np.ndarray, max_dim: int = 640) -> str:
    h, w = rgb_img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        rgb_img = cv2.resize(rgb_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    pil_im = Image.fromarray(rgb_img.astype(np.uint8))
    buf = io.BytesIO()
    pil_im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def inspect_metadata_and_c2pa(raw_bytes: bytes, pil_img: Image.Image) -> Dict[str, Any]:
    """Extract EXIF metadata, check C2PA/JUMBF provenance markers, and scan software tags."""
    exif_dict: Dict[str, str] = {}
    try:
        raw_exif = pil_img.getexif()
        if raw_exif:
            for tag_id, value in raw_exif.items():
                tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
                val_str = str(value).strip()
                if len(val_str) <= 160:
                    exif_dict[tag_name] = val_str
    except Exception:
        pass

    lower_head = raw_bytes[:262144].lower()
    has_c2pa_marker = (b"c2pa" in lower_head) or (b"jumb" in lower_head and b"c2ma" in lower_head)

    searchable_text = " ".join(
        [f"{k}:{v}" for k, v in exif_dict.items()]
        + [str(v) for v in pil_img.info.values() if isinstance(v, (str, bytes))]
    ).lower()

    detected_ai_tags = [h for h in AI_SOFTWARE_HINTS if h in searchable_text]
    detected_edit_tags = [h for h in EDIT_SOFTWARE_HINTS if h in searchable_text]
    camera_fields = [k for k in ("Make", "Model", "DateTimeOriginal", "LensModel") if k in exif_dict]

    return {
        "has_exif": len(exif_dict) > 0,
        "exif_field_count": len(exif_dict),
        "has_camera_exif": len(camera_fields) >= 2,
        "camera_fields_present": camera_fields,
        "software_tag": exif_dict.get("Software"),
        "c2pa_marker_detected": has_c2pa_marker,
        "detected_ai_software_hints": detected_ai_tags,
        "detected_edit_software_hints": detected_edit_tags,
        "sample_exif": dict(list(exif_dict.items())[:12]),
        "can_reveal": (
            "Presence of camera capture tags, editing software strings, or C2PA Content Credentials "
            "manifests embedded in the file header."
        ),
        "cannot_prove": (
            "Missing EXIF or missing C2PA does NOT prove manipulation—WhatsApp, Instagram, X, and "
            "screenshots routinely strip metadata. Conversely, EXIF tags can be spoofed."
        ),
    }


def compute_ela(pil_img: Image.Image, quality: int = 90) -> Tuple[Dict[str, Any], np.ndarray, str]:
    """Compute genuine Error Level Analysis + localized peak-to-median outlier ratio."""
    rgb = pil_img.convert("RGB")
    orig_arr = np.asarray(rgb, dtype=np.float32)

    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved_arr = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)

    diff = np.abs(orig_arr - resaved_arr)
    gray_diff = diff.mean(axis=2)

    mean_ela = float(gray_diff.mean())
    std_ela = float(gray_diff.std())
    p95_ela = float(np.percentile(gray_diff, 95))

    # Block-wise (16x16) regional inconsistency & peak-to-median outlier ratio
    h, w = gray_diff.shape
    bh, bw = max(h // 16, 1), max(w // 16, 1)
    cropped = gray_diff[: bh * 16, : bw * 16]
    if cropped.size > 0:
        blocks = cropped.reshape(bh, 16, bw, 16).mean(axis=(1, 3)).flatten()
        block_cv = float(blocks.std() / (blocks.mean() + 1e-5))
        median_block = float(np.median(blocks))
        p98_block = float(np.percentile(blocks, 98))
        peak_to_median = float(p98_block / (median_block + 0.15))
    else:
        block_cv = 0.0
        peak_to_median = 1.0

    scale = max(float(np.percentile(gray_diff, 99.5)), 1.0)
    norm_ela = np.clip(gray_diff / scale, 0.0, 1.0)
    ela_bgr = cv2.applyColorMap(np.uint8(norm_ela * 255), cv2.COLORMAP_INFERNO)
    ela_rgb = cv2.cvtColor(ela_bgr, cv2.COLOR_BGR2RGB)

    metrics = {
        "recompression_quality": quality,
        "mean_error_level": round(mean_ela, 3),
        "std_error_level": round(std_ela, 3),
        "p95_error_level": round(p95_ela, 3),
        "regional_inconsistency_cv": round(block_cv, 3),
        "peak_to_median_ratio": round(peak_to_median, 3),
        "can_reveal": (
            "Localized differences in JPEG compression error across regions, which can highlight "
            "recently spliced patches saved at a different compression history."
        ),
        "cannot_prove": (
            "High-contrast edges, sharp text, PNG sources, and multi-generation social media re-saves "
            "naturally show bright ELA regions. ELA alone is never proof of forgery."
        ),
    }
    return metrics, norm_ela, _encode_png_b64(ela_rgb)


def compute_fft_analysis(rgb_arr: np.ndarray) -> Tuple[Dict[str, Any], str]:
    """2D Fast Fourier Transform frequency-domain analysis and radial power ratio."""
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    resized = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
    f = np.fft.fft2(resized)
    fshift = np.fft.fftshift(f)
    mag = np.log1p(np.abs(fshift))

    yy, xx = np.ogrid[:512, :512]
    dist = np.sqrt((yy - 256) ** 2 + (xx - 256) ** 2)
    low_band = float(mag[(dist >= 8) & (dist < 64)].mean())
    mid_band = float(mag[(dist >= 64) & (dist < 160)].mean())
    high_band = float(mag[(dist >= 160) & (dist <= 250)].mean())

    high_to_low_ratio = high_band / (low_band + 1e-6)
    mid_to_low_ratio = mid_band / (low_band + 1e-6)

    mag_norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-6)
    spec_bgr = cv2.applyColorMap(np.uint8(mag_norm * 255), cv2.COLORMAP_VIRIDIS)
    spec_rgb = cv2.cvtColor(spec_bgr, cv2.COLOR_BGR2RGB)

    metrics = {
        "low_freq_energy": round(low_band, 3),
        "mid_freq_energy": round(mid_band, 3),
        "high_freq_energy": round(high_band, 3),
        "high_to_low_ratio": round(high_to_low_ratio, 4),
        "mid_to_low_ratio": round(mid_to_low_ratio, 4),
        "can_reveal": (
            "Unusual high-frequency roll-off or periodic spectral peaks introduced by generative "
            "upsampling, heavy smoothing, or resampling filters."
        ),
        "cannot_prove": (
            "Out-of-focus photography, smartphone beauty filters, and aggressive JPEG compression "
            "also suppress high frequencies without malicious manipulation."
        ),
    }
    return metrics, _encode_png_b64(spec_rgb, max_dim=512)


def compute_noise_residual(rgb_arr: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray, str]:
    """High-pass noise residual analysis with localized noise-floor outlier detection."""
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    denoised = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    residual = np.abs(gray - denoised)

    h, w = residual.shape
    grid = 8
    bh, bw = max(h // grid, 1), max(w // grid, 1)
    cell_stds: List[float] = []
    heat = np.zeros((h, w), dtype=np.float32)

    for r in range(grid):
        for c in range(grid):
            y0, y1 = r * bh, (r + 1) * bh if r < grid - 1 else h
            x0, x1 = c * bw, (c + 1) * bw if c < grid - 1 else w
            patch = residual[y0:y1, x0:x1]
            s = float(patch.std())
            cell_stds.append(s)
            heat[y0:y1, x0:x1] = s

    arr_stds = np.asarray(cell_stds, dtype=np.float32)
    mean_noise = float(arr_stds.mean())
    std_noise = float(arr_stds.std())
    noise_inconsistency = float(std_noise / (mean_noise + 1e-5))
    median_noise = float(np.median(arr_stds))
    p95_noise = float(np.percentile(arr_stds, 95))
    p05_noise = float(np.percentile(arr_stds, 5))
    # Captures BOTH unusually noisy pasted patches and unusually smooth synthetic/edited patches
    noise_contrast_ratio = float(max(p95_noise / (median_noise + 0.1), median_noise / (p05_noise + 0.1)))

    # Highlight deviations from median noise floor (both spikes and drops)
    dev_map = np.abs(heat - median_noise)
    h_norm = (dev_map - dev_map.min()) / (dev_map.max() - dev_map.min() + 1e-6)
    h_smooth = cv2.GaussianBlur(h_norm, (0, 0), sigmaX=max(min(h, w) / 40.0, 2.0))
    noise_bgr = cv2.applyColorMap(np.uint8(np.clip(h_smooth, 0, 1) * 255), cv2.COLORMAP_MAGMA)
    noise_rgb = cv2.cvtColor(noise_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb_arr, 0.55, noise_rgb, 0.45, 0)

    metrics = {
        "mean_residual_noise": round(mean_noise, 3),
        "regional_noise_inconsistency": round(noise_inconsistency, 3),
        "noise_contrast_ratio": round(noise_contrast_ratio, 3),
        "can_reveal": (
            "Mismatched sensor-noise floors between foreground objects and background regions, "
            "a common trace of copy-move or cross-photo splicing."
        ),
        "cannot_prove": (
            "Uniform skies, dark shadows, and shallow depth-of-field naturally have different "
            "local noise variance than textured subjects."
        ),
    }
    return metrics, h_smooth, _encode_png_b64(overlay)


def analyze_faces(rgb_arr: np.ndarray) -> Tuple[Dict[str, Any], Optional[str]]:
    """Detect faces via OpenCV Haar Cascade and compare interior vs boundary texture/color."""
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    faces = []
    try:
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is not None:
            data_obj = getattr(cv2, "data", None)
            haarcascades = getattr(data_obj, "haarcascades", None) if data_obj else None
            if haarcascades:
                cascade_path = haarcascades + "haarcascade_frontalface_default.xml"
                face_cascade = cascade_cls(cascade_path)
                if not face_cascade.empty():
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    except Exception:
        faces = []

    preview = rgb_arr.copy()
    face_details: List[Dict[str, Any]] = []
    max_boundary_ratio = 0.0

    h_img, w_img = gray.shape
    for idx, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(preview, (x, y), (x + w, y + h), (29, 78, 216), 3)
        face_gray = gray[y : y + h, x : x + w]
        inner_lap = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())

        pad = max(int(0.2 * w), 10)
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, w_img), min(y + h + pad, h_img)
        ring_patch = gray[y0:y1, x0:x1]
        ring_lap = float(cv2.Laplacian(ring_patch, cv2.CV_64F).var())

        blur_mismatch = abs(inner_lap - ring_lap) / (max(inner_lap, ring_lap) + 1e-5)
        max_boundary_ratio = max(max_boundary_ratio, blur_mismatch)

        face_details.append({
            "face_index": idx + 1,
            "bbox": [int(x), int(y), int(w), int(h)],
            "interior_sharpness": round(inner_lap, 2),
            "boundary_sharpness_mismatch": round(blur_mismatch, 3),
        })

    metrics = {
        "faces_detected": len(face_details),
        "faces": face_details,
        "max_boundary_mismatch": round(max_boundary_ratio, 3),
        "can_reveal": (
            "Presence of frontal faces and sharpness/blending mismatches between facial interiors "
            "and surrounding hair/neck boundaries."
        ),
        "cannot_prove": (
            "Portrait mode bokeh, beauty smoothing, and studio lighting can cause sharpness "
            "differences on authentic portraits; profile faces may not trigger Haar detection."
        ),
    }
    preview_b64 = _encode_png_b64(preview) if len(face_details) > 0 else None
    return metrics, preview_b64


def assess_image_quality(rgb_arr: np.ndarray, file_size_bytes: int) -> Dict[str, Any]:
    """Evaluate resolution, sharpness, and compression quality for forensic reliability warnings."""
    h, w = rgb_arr.shape[:2]
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bpp = (file_size_bytes * 8.0) / max(float(h * w), 1.0)

    warnings: List[str] = []
    if min(h, w) < 256:
        warnings.append(
            f"Low image resolution ({w}x{h} px): fine forensic traces and facial artifacts may be lost."
        )
    if sharpness < 25.0:
        warnings.append(
            f"Heavy blur or smoothing detected (Laplacian variance {sharpness:.1f}): reduces model reliability."
        )
    if bpp < 0.35:
        warnings.append(
            f"Aggressive compression ({bpp:.2f} bits/pixel): social-media re-encoding can mask or mimic tampering."
        )

    quality_tier = "sufficient"
    if len(warnings) >= 2 or min(h, w) < 160:
        quality_tier = "insufficient"
    elif len(warnings) == 1:
        quality_tier = "degraded"

    return {
        "width": int(w),
        "height": int(h),
        "file_size_bytes": int(file_size_bytes),
        "sharpness_laplacian": round(sharpness, 2),
        "bits_per_pixel": round(bpp, 3),
        "quality_tier": quality_tier,
        "warnings": warnings,
    }


def run_full_forensic_suite(raw_bytes: bytes, pil_img: Image.Image) -> Dict[str, Any]:
    """Execute all deterministic forensic analyzers and return structured metrics + base64 visuals."""
    rgb_arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

    metadata = inspect_metadata_and_c2pa(raw_bytes, pil_img)
    quality = assess_image_quality(rgb_arr, len(raw_bytes))
    ela_metrics, ela_norm, ela_b64 = compute_ela(pil_img, quality=90)
    fft_metrics, fft_b64 = compute_fft_analysis(rgb_arr)
    noise_metrics, noise_norm, noise_b64 = compute_noise_residual(rgb_arr)
    face_metrics, face_preview_b64 = analyze_faces(rgb_arr)

    combined_map = np.clip(0.55 * ela_norm + 0.45 * noise_norm, 0.0, 1.0)
    comb_bgr = cv2.applyColorMap(np.uint8(combined_map * 255), cv2.COLORMAP_JET)
    comb_rgb = cv2.cvtColor(comb_bgr, cv2.COLOR_BGR2RGB)
    combined_overlay = cv2.addWeighted(rgb_arr, 0.58, comb_rgb, 0.42, 0)

    return {
        "quality": quality,
        "metadata": metadata,
        "ela": ela_metrics,
        "fft": fft_metrics,
        "noise": noise_metrics,
        "face_analysis": face_metrics,
        "visuals": {
            "original_preview_b64": _encode_png_b64(rgb_arr),
            "ela_heatmap_b64": ela_b64,
            "fft_spectrum_b64": fft_b64,
            "noise_overlay_b64": noise_b64,
            "anomaly_heatmap_b64": _encode_png_b64(combined_overlay),
            "face_preview_b64": face_preview_b64,
        },
    }
