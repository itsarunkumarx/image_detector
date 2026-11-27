"""
Image-Based Abuse, Blackmail & Cybercrime Complaint Assistance Module.

Provides ethical, non-judgmental evidence preservation guidance, checklists,
on-device StopNCII.org hashing instructions, and verified India official
cybercrime reporting resources.
"""

from __future__ import annotations

from typing import Any, Dict


def get_cybercrime_assistance_payload() -> Dict[str, Any]:
    return {
        "ethical_guardrails": [
            "Image manipulation alone does not prove malicious intent—creative editing, filters, and memes are common.",
            "This platform CANNOT identify the person who created, edited, or distributed an image.",
            "Automated forensic scores do NOT prove criminal guilt; formal investigation requires law enforcement.",
            "Never automatically upload private or intimate images to external third-party websites.",
        ],
        "what_is_manipulation": (
            "Digital image manipulation includes splicing a face onto another body, AI-generating synthetic "
            "likenesses, or editing contexts to deceive or coerce. Knowing an image shows manipulation signals "
            "can help you document the incident calmly and preserve digital evidence for authorities."
        ),
        "evidence_preservation_checklist": [
            {
                "id": "original_file",
                "title": "Preserve the original file untouched",
                "detail": "Save the received image directly without editing, cropping, or forwarding it through WhatsApp/Instagram (which strip metadata and alter hashes).",
            },
            {
                "id": "threat_messages",
                "title": "Capture full threat & blackmail conversations",
                "detail": "Take uncropped screenshots showing the sender's username, phone number, profile picture, full message thread, and date/time headers.",
            },
            {
                "id": "urls_accounts",
                "title": "Document exact URLs and account identifiers",
                "detail": "Copy full profile links, post URLs, account IDs, handles, and any linked email addresses or phone numbers before blocking.",
            },
            {
                "id": "timestamps",
                "title": "Maintain a chronological timestamp log",
                "detail": "Record exact dates and times (IST/UTC) of first contact, each threat, any platform report ticket IDs, and when content was posted.",
            },
            {
                "id": "payment_demands",
                "title": "Document payment or extortion demands (do not pay)",
                "detail": "Record UPI IDs, bank account numbers, QR codes, crypto wallet addresses, and demanded amounts. Paying rarely stops extortion.",
            },
            {
                "id": "hash_and_report",
                "title": "Store SHA-256 hash & AI-assisted screening PDF",
                "detail": "Attach the SHA-256 digest and downloaded forensic screening report alongside your original evidence folder.",
            },
        ],
        "official_links": [
            {
                "name": "National Cyber Crime Reporting Portal (India)",
                "url": "https://www.cybercrime.gov.in/home",
                "description": "Official Ministry of Home Affairs portal to file cybercrime complaints online (including dedicated reporting for crimes against women and children).",
            },
            {
                "name": "National Cyber Crime Helpline (India): 1930",
                "url": "https://www.cybercrime.gov.in/contactus",
                "description": "Dial 1930 immediately if financial extortion or online fraud is involved, or visit your nearest Cyber Crime Police Station.",
            },
            {
                "name": "StopNCII.org (On-Device Intimate Image Hashing)",
                "url": "https://stopncii.org/",
                "description": "Free SWGfL tool for adults (18+): generates a digital hash directly on your device without uploading the intimate image, helping participating platforms block its spread.",
            },
            {
                "name": "C2PA Content Credentials",
                "url": "https://c2pa.org/",
                "description": "Open standard for verifying cryptographic image provenance and edit histories.",
            },
        ],
        "immediate_safety_steps": [
            "Do not pay extortion demands or send additional images.",
            "Pause before deleting chats—capture full evidence screenshots first, then block and report the account.",
            "Tighten privacy settings on Instagram, Facebook, WhatsApp, and LinkedIn, and enable two-factor authentication.",
            "Reach out to a trusted family member, counselor, or local cybercrime police station for support.",
        ],
    }
