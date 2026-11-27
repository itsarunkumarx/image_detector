"""
Privacy, Security & Safe Image Decoding Utilities.

Enforces:
- Strict file-size cap (10 MB)
- Magic-byte / Pillow format validation (JPEG, PNG, WebP only)
- Decompression-bomb guard (MAX_IMAGE_PIXELS)
- Ephemeral temporary handling with automatic cleanup (zero permanent raw image storage)
- Sliding-window per-IP rate limiting
"""

from __future__ import annotations

import hashlib
import io
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Tuple

from fastapi import HTTPException
from PIL import Image

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
Image.MAX_IMAGE_PIXELS = 25_000_000  # Prevent decompression bombs


def validate_and_decode_image(raw_bytes: bytes, filename: str) -> Tuple[Image.Image, str, str]:
    """Validate bytes safely without trusting client MIME headers; return (PIL.Image, format, sha256)."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
        )

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes))
        fmt = (img.format or "").upper()
    except Image.DecompressionBombError:
        raise HTTPException(status_code=400, detail="Image exceeds safe pixel resolution limit.")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported image format '{fmt or 'unknown'}'. Allowed formats: JPEG, PNG, WebP.",
        )

    return img, fmt, sha256_hex


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> None:
        now = time.monotonic()
        dq = self._hits[client_key]
        while dq and (now - dq[0]) > self.window_seconds:
            dq.popleft()
        if len(dq) >= self.max_requests:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait a minute before uploading again.",
            )
        dq.append(now)
