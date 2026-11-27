"""
Privacy-First Metadata-Only Analysis History Store.

Supports MongoDB Atlas (`MONGODB_URI` env var) with automatic clean SQLite fallback
for zero-setup local college demonstrations. NEVER stores raw uploaded images.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


class AnalysisHistoryStore:
    def __init__(self, sqlite_path: str = "data/analysis_history.db") -> None:
        self.mongo_collection = None
        self.backend_name = "sqlite"
        mongo_uri = os.getenv("MONGODB_URI", "").strip()

        if mongo_uri:
            try:
                from pymongo import MongoClient

                client = MongoClient(mongo_uri, serverSelectionTimeoutMS=3000)
                client.admin.command("ping")
                db_name = os.getenv("MONGODB_DB", "veritas_forensics")
                self.mongo_collection = client[db_name]["analyses"]
                self.backend_name = "mongodb"
            except Exception:
                self.mongo_collection = None

        self.sqlite_path = Path(sqlite_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite()

    def _init_sqlite(self) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_record(self, record: Dict[str, Any]) -> None:
        """Persist metadata-only analysis summary (strips large base64 visuals from DB)."""
        storable = {
            k: v for k, v in record.items() if k != "visuals"
        }
        if self.mongo_collection is not None:
            self.mongo_collection.replace_one(
                {"analysis_id": record["analysis_id"]}, storable, upsert=True
            )
            return

        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses
                (analysis_id, created_at, filename, sha256, verdict, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record["analysis_id"],
                    record["analysis_timestamp"],
                    record["image_summary"]["filename"],
                    record["image_summary"]["sha256"],
                    record["classification"]["verdict"],
                    json.dumps(storable),
                ),
            )
            conn.commit()

    def list_records(self, limit: int = 25) -> List[Dict[str, Any]]:
        if self.mongo_collection is not None:
            docs = list(
                self.mongo_collection.find({}, {"_id": 0}).sort("analysis_timestamp", -1).limit(limit)
            )
            return docs

        with sqlite3.connect(self.sqlite_path) as conn:
            rows = conn.execute(
                "SELECT payload_json FROM analyses ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def get_record(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        if self.mongo_collection is not None:
            return self.mongo_collection.find_one({"analysis_id": analysis_id}, {"_id": 0})

        with sqlite3.connect(self.sqlite_path) as conn:
            row = conn.execute(
                "SELECT payload_json FROM analyses WHERE analysis_id = ?", (analysis_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None
