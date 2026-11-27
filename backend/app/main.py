"""
FastAPI Backend for AI-Powered Image Forensics & Cybercrime Complaint Assistance.

Endpoints:
  GET  /api/health
  GET  /api/model-info
  GET  /api/datasets
  GET  /api/cybercrime-resources
  POST /api/analyze
  GET  /api/history
  GET  /api/report/{analysis_id}/pdf
"""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

# Ensure project root is importable for `ml.*`
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

from app.api.cybercrime import get_cybercrime_assistance_payload
from app.core.security import SlidingWindowRateLimiter, validate_and_decode_image
from app.db.storage import AnalysisHistoryStore
from app.forensics.engine import run_full_forensic_suite
from app.models.inference import ForensicInferenceService
from app.reports.pdf_generator import generate_forensic_pdf
from ml.datasets import DATASET_REGISTRY
from dataclasses import asdict


app = FastAPI(
    title="Veritas AI Image Forensics & Cybercrime Assistance API",
    version="1.0.0",
    description=(
        "Explainable multi-label image forensics, C2PA/EXIF compliance verification, "
        "downloadable PDF reporting, and victim cybercrime assistance."
    ),
)

allowed_origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

rate_limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)
inference_service = ForensicInferenceService()
history_store = AnalysisHistoryStore(
    sqlite_path=os.getenv("SQLITE_PATH", str(ROOT_DIR / "data" / "analysis_history.db"))
)

# Short-lived in-memory visual cache (only last 8 analyses; never written to disk)
_EPHEMERAL_VISUAL_CACHE: Dict[str, Dict[str, Any]] = {}
_MAX_CACHE_ITEMS = 8


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "storage_backend": history_store.backend_name,
        "inference_mode": inference_service.inference_mode,
        "permanent_image_storage": False,
    }


@app.get("/api/model-info")
def model_info() -> Dict[str, Any]:
    return inference_service.get_model_info()


@app.get("/api/datasets")
def dataset_documentation() -> Dict[str, Any]:
    return {"datasets": [asdict(d) for d in DATASET_REGISTRY]}


@app.get("/api/cybercrime-resources")
def cybercrime_resources() -> Dict[str, Any]:
    return get_cybercrime_assistance_payload()


@app.post("/api/analyze")
async def analyze_image(request: Request, file: UploadFile = File(...)) -> Dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    rate_limiter.check(client_ip)

    raw_bytes = await file.read()
    safe_name = Path(file.filename or "uploaded_image").name
    pil_img, img_format, sha256_hex = validate_and_decode_image(raw_bytes, safe_name)

    # Demonstrate strict ephemeral temp-file discipline with guaranteed cleanup
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="veritas_", suffix=".tmp", delete=False) as tf:
            tf.write(raw_bytes)
            tmp_path = Path(tf.name)

        forensic_full = run_full_forensic_suite(raw_bytes, pil_img)
        visuals = forensic_full.pop("visuals")
        classification = inference_service.predict(pil_img, forensic_full)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    analysis_id = f"VR-{uuid.uuid4().hex[:10].upper()}"
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    record: Dict[str, Any] = {
        "analysis_id": analysis_id,
        "analysis_timestamp": timestamp_utc,
        "image_summary": {
            "filename": safe_name,
            "format": img_format,
            "width": forensic_full["quality"]["width"],
            "height": forensic_full["quality"]["height"],
            "file_size_bytes": len(raw_bytes),
            "sha256": sha256_hex,
        },
        "classification": classification,
        "forensics": forensic_full,
        "visuals": visuals,
    }

    # Save metadata-only record (raw image & base64 visuals are NOT persisted)
    history_store.save_record(record)

    # Cache visuals briefly in RAM for immediate PDF report download
    if len(_EPHEMERAL_VISUAL_CACHE) >= _MAX_CACHE_ITEMS:
        oldest_key = next(iter(_EPHEMERAL_VISUAL_CACHE))
        _EPHEMERAL_VISUAL_CACHE.pop(oldest_key, None)
    _EPHEMERAL_VISUAL_CACHE[analysis_id] = visuals

    return record


@app.get("/api/history")
def get_history(limit: int = 20) -> Dict[str, Any]:
    capped = max(1, min(limit, 100))
    return {"items": history_store.list_records(limit=capped)}


@app.get("/api/report/{analysis_id}/pdf")
def download_pdf_report(analysis_id: str) -> Response:
    record = history_store.get_record(analysis_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Analysis record '{analysis_id}' not found.")
    visuals = _EPHEMERAL_VISUAL_CACHE.get(analysis_id)
    pdf_bytes = generate_forensic_pdf(record, visuals=visuals)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="forensic-report-{analysis_id}.pdf"'
        },
    )
