"""
Automated End-to-End Verification Suite for Veritas Image Forensics.

Synthesizes 3 realistic test images (clean high-res texture, spliced/edited image,
and low-res heavily compressed image), exercises every FastAPI endpoint via
TestClient, verifies zero temp-file leakage, and exports a sample PDF report.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.main import app  # noqa: E402


def make_clean_photo_bytes() -> bytes:
    rng = np.random.default_rng(7)
    y = np.linspace(40, 210, 512, dtype=np.float32)[:, None]
    x = np.linspace(30, 190, 512, dtype=np.float32)[None, :]
    r = np.clip(y + rng.normal(0, 6, (512, 512)), 0, 255)
    g = np.clip(0.5 * x + 0.5 * y + rng.normal(0, 6, (512, 512)), 0, 255)
    b = np.clip(255 - 0.6 * x + rng.normal(0, 6, (512, 512)), 0, 255)
    img = np.stack([r, g, b], axis=2).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=94)
    return buf.getvalue()


def make_spliced_tampered_bytes() -> bytes:
    base = Image.open(io.BytesIO(make_clean_photo_bytes())).convert("RGB")
    arr = np.asarray(base).copy()
    # Splice a sharp synthetic block with completely different noise floor & edges
    patch = np.zeros((160, 160, 3), dtype=np.uint8)
    patch[:, :, 0] = 235
    patch[:, :, 1] = 85
    patch[:, :, 2] = 45
    cv2.circle(patch, (80, 80), 55, (255, 255, 255), -1)
    cv2.putText(patch, "EDIT", (28, 92), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
    arr[170:330, 170:330] = patch
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def make_low_res_bytes() -> bytes:
    img = np.full((96, 96, 3), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=30)
    return buf.getvalue()


def run_tests() -> None:
    client = TestClient(app)

    # 1. Health, Model Info, Datasets, Cybercrime Resources
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok", r.text
    assert r.json()["permanent_image_storage"] is False

    r = client.get("/api/model-info")
    assert r.status_code == 200 and r.json()["overlapping_taxonomy"] is True

    r = client.get("/api/datasets")
    assert r.status_code == 200 and len(r.json()["datasets"]) == 5

    r = client.get("/api/cybercrime-resources")
    assert r.status_code == 200
    assert any("cybercrime.gov.in" in l["url"] for l in r.json()["official_links"])
    assert any("stopncii.org" in l["url"] for l in r.json()["official_links"])

    # 2. Invalid file rejection
    r = client.post("/api/analyze", files={"file": ("bad.txt", b"not an image", "text/plain")})
    assert r.status_code == 400

    # 3. Analyze 3 distinct test images and verify temp cleanup
    tmp_dir = Path(tempfile.gettempdir())
    before_tmps = set(tmp_dir.glob("veritas_*.tmp"))

    samples = [
        ("clean_sample.jpg", make_clean_photo_bytes(), "image/jpeg"),
        ("spliced_sample.png", make_spliced_tampered_bytes(), "image/png"),
        ("lowres_sample.jpg", make_low_res_bytes(), "image/jpeg"),
    ]
    sample_id = None
    for fname, data, mime in samples:
        res = client.post("/api/analyze", files={"file": (fname, data, mime)})
        assert res.status_code == 200, f"Failed on {fname}: {res.text}"
        body = res.json()
        cls = body["classification"]
        print(
            f"[OK] {fname} -> verdict='{cls['verdict']}' | "
            f"orig={cls['category_scores']['original']:.2f}, "
            f"ai={cls['category_scores']['ai_generated']:.2f}, "
            f"swap={cls['category_scores']['face_swapped']:.2f}, "
            f"manip={cls['category_scores']['manipulated']:.2f}, "
            f"unc={cls['uncertainty_score']:.2f}"
        )
        assert body["visuals"]["ela_heatmap_b64"]
        assert body["visuals"]["fft_spectrum_b64"]
        assert body["visuals"]["anomaly_heatmap_b64"]
        if fname == "spliced_sample.png":
            sample_id = body["analysis_id"]
        if fname == "lowres_sample.jpg":
            assert len(cls["forensic_warnings"]) >= 1

    after_tmps = set(tmp_dir.glob("veritas_*.tmp"))
    assert before_tmps == after_tmps, "Temporary uploaded files were not cleaned up!"

    # 4. History & PDF Forensic Report generation
    hist = client.get("/api/history")
    assert hist.status_code == 200 and len(hist.json()["items"]) >= 3

    pdf_res = client.get(f"/api/report/{sample_id}/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-") and len(pdf_res.content) > 5000

    out_pdf = PROJECT_ROOT.parent / "sample_forensic_report.pdf"
    out_pdf.write_bytes(pdf_res.content)
    print(f"[OK] Generated verified sample PDF report ({len(pdf_res.content)} bytes) -> {out_pdf}")
    print("ALL END-TO-END CHECKS PASSED!")


if __name__ == "__main__":
    run_tests()
