"""
Downloadable Forensic PDF Report Generator (ReportLab).

Generates a structured, clean PDF report clearly marked as AI-assisted analysis
(NOT a certified forensic expert report), embedding category scores, forensic
observations, visual evidence thumbnails, limitations, and preservation guidance.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _b64_to_rl_image(b64_str: Optional[str], width_mm: float = 52.0, height_mm: float = 39.0):
    if not b64_str:
        return None
    raw = base64.b64decode(b64_str)
    buf = io.BytesIO(raw)
    img = RLImage(buf, width=width_mm * mm, height=height_mm * mm, kind="proportional")
    return img


def generate_forensic_pdf(
    record: Dict[str, Any],
    visuals: Optional[Dict[str, Optional[str]]] = None,
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"Forensic Analysis Report {record['analysis_id']}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#111827"),
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1F2937"),
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#7C2D12"),
        backColor=colors.HexColor("#FFF7ED"),
        borderPadding=6,
    )

    story = []
    story.append(Paragraph("AI-Assisted Image Forensic Analysis Report", title_style))
    story.append(
        Paragraph(
            "<b>IMPORTANT NOTICE:</b> This document is an automated <b>AI-assisted screening report</b> "
            "and is <b>NOT</b> a certified legal or court-admissible forensic expert examination. "
            "It does not establish criminal intent, guilt, or attacker identity.",
            disclaimer_style,
        )
    )
    story.append(Spacer(1, 8))

    img_sum = record["image_summary"]
    cls = record["classification"]
    forensics = record["forensics"]

    # Case & Image Summary Table
    story.append(Paragraph("1. Case & Image Summary", h2_style))
    meta_rows = [
        ["Report / Case ID", record["analysis_id"], "Analysis Timestamp (UTC)", record["analysis_timestamp"]],
        ["Filename", img_sum["filename"][:32], "Format & Dimensions", f"{img_sum['format']} ({img_sum['width']}x{img_sum['height']} px)"],
        ["File Size", f"{img_sum['file_size_bytes']:,} bytes", "Model Version / Mode", f"v{cls['model_version']} ({cls['inference_mode']})"],
        ["SHA-256 Digest", img_sum["sha256"][:32] + "...", "Quality Tier", forensics["quality"]["quality_tier"].upper()],
    ]
    meta_table = Table(meta_rows, colWidths=[34 * mm, 54 * mm, 40 * mm, 46 * mm])
    meta_table.setStyle(
        TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#111827")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F3F4F6")),
            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F3F4F6")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(meta_table)

    # Classification Results Table
    story.append(Paragraph("2. Multi-Label Detection Results (Overlapping Categories)", h2_style))
    story.append(
        Paragraph(
            f"<b>Overall Verdict:</b> {cls['verdict']} &nbsp;|&nbsp; "
            f"<b>Uncertainty Score:</b> {cls['uncertainty_score']:.1%}",
            body_style,
        )
    )
    story.append(Spacer(1, 4))

    scores = cls["category_scores"]
    score_rows = [
        ["Category", "Score", "Interpretation Note"],
        ["Original / Authentic", f"{scores['original']:.1%}", "Derived complement across non-authentic heads"],
        ["AI-Generated / Synthetic", f"{scores['ai_generated']:.1%}", "Diffusion / GAN spectral & metadata indicators"],
        ["Face-Swapped", f"{scores['face_swapped']:.1%}", "Conditional on detected frontal face boundary cues"],
        ["Manipulated / Edited", f"{scores['manipulated']:.1%}", "Splicing, compositing, ELA & noise inconsistency"],
    ]
    score_table = Table(score_rows, colWidths=[48 * mm, 24 * mm, 102 * mm])
    score_table.setStyle(
        TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ALIGN", (1, 1), (1, -1), "RIGHT"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(score_table)

    # Visual Evidence Strip (if available in memory during request)
    if visuals:
        orig_im = _b64_to_rl_image(visuals.get("original_preview_b64"))
        heat_im = _b64_to_rl_image(cls.get("gradcam_heatmap_b64") or visuals.get("anomaly_heatmap_b64"))
        fft_im = _b64_to_rl_image(visuals.get("fft_spectrum_b64"))
        cells = [im for im in (orig_im, heat_im, fft_im) if im is not None]
        if cells:
            story.append(Paragraph("3. Visual Forensic Evidence", h2_style))
            labels = ["Uploaded Image", "Forensic / Grad-CAM Map", "2D FFT Spectrum"][: len(cells)]
            vis_tbl = Table([cells, labels], colWidths=[58 * mm] * len(cells))
            vis_tbl.setStyle(
                TableStyle([
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTSIZE", (0, 1), (-1, 1), 8),
                    ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#4B5563")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                ])
            )
            story.append(vis_tbl)

    # Technical Observations
    story.append(Paragraph("4. Forensic Observations & Reasoning", h2_style))
    for line in cls["reasoning"]:
        story.append(Paragraph(f"&bull; {line}", body_style))
    for warn in cls.get("forensic_warnings", []):
        story.append(Paragraph(f"&bull; <b>Quality Warning:</b> {warn}", body_style))

    # Limitations & Evidence Preservation
    story.append(Paragraph("5. Limitations & Evidence Preservation Recommendations", h2_style))
    for lim in cls["limitations"]:
        story.append(Paragraph(f"&bull; {lim}", body_style))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>If this image is part of harassment or blackmail:</b> Preserve the original unedited file "
            "(do not re-save or forward via messaging apps), record the SHA-256 digest above, capture full "
            "screenshots of threat messages, sender handles/URLs, payment demands, and UTC/IST timestamps. "
            "In India, report immediately at <b>https://www.cybercrime.gov.in</b> or dial <b>1930</b>. "
            "For non-consensual intimate images, generate an on-device hash at <b>https://stopncii.org</b>.",
            body_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
