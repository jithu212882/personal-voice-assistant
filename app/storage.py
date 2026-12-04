"""Local SQLite + atomic JSON callback storage with optional Google Sheets forwarding."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

IST = ZoneInfo("Asia/Kolkata")


def _clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(value.split()).strip()
    return cleaned or None


def normalize_database_url(database_url: str | None) -> str | None:
    """Normalize postgres:// URIs to postgresql:// for psycopg2/Supabase."""
    if not database_url:
        return None
    cleaned = database_url.strip()
    if not cleaned:
        return None
    if cleaned.startswith("postgres://"):
        return "postgresql://" + cleaned[len("postgres://") :]
    return cleaned


class CallbackStorage:
    """Persists caller callback notes to PostgreSQL (if configured) or SQLite + JSON."""

    def __init__(
        self,
        sqlite_path: str,
        json_path: str,
        google_sheets_webhook_url: str = "",
        database_url: str | None = None,
    ) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.json_path = Path(json_path)
        self.google_sheets_webhook_url = google_sheets_webhook_url.strip()
        self.database_url = normalize_database_url(database_url)
        self._init_storage()

    def _init_storage(self) -> None:
        if self.database_url:
            import psycopg2

            with psycopg2.connect(self.database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS callbacks (
                            id SERIAL PRIMARY KEY,
                            caller_name TEXT NOT NULL,
                            reason TEXT NOT NULL,
                            caller_phone TEXT,
                            notes TEXT,
                            schedule_state TEXT,
                            timestamp_ist TEXT NOT NULL
                        )
                        """
                    )
                conn.commit()
            return

        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS callbacks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    caller_name TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    caller_phone TEXT,
                    notes TEXT,
                    schedule_state TEXT,
                    timestamp_ist TEXT NOT NULL
                )
                """
            )
            conn.commit()

        if not self.json_path.exists():
            self._write_json_atomic([])

    def _write_json_atomic(self, records: list[dict[str, Any]]) -> None:
        payload = json.dumps(records, indent=2, ensure_ascii=False)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.json_path.parent),
            prefix=".callbacks_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                tmp_file.write(payload)
            os.replace(tmp_path, self.json_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    async def save_callback(
        self,
        caller_name: str | None,
        reason: str,
        caller_phone: str | None = None,
        notes: str | None = None,
        schedule_state: str | None = None,
        timestamp_ist: str | None = None,
    ) -> dict[str, Any]:
        """Save a callback note to SQLite, atomic JSON, and optionally Google Sheets."""
        clean_reason = " ".join((reason or "").split()).strip()
        if not clean_reason:
            raise ValueError("reason must be a non-empty string.")

        clean_name = _clean_optional(caller_name) or "Unknown"
        clean_phone = _clean_optional(caller_phone)
        clean_notes = _clean_optional(notes)
        clean_state = _clean_optional(schedule_state)
        ts = _clean_optional(timestamp_ist) or datetime.now(IST).isoformat()

        if self.database_url:
            import psycopg2

            with psycopg2.connect(self.database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO callbacks (
                            caller_name, reason, caller_phone, notes, schedule_state, timestamp_ist
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        RETURNING id
                        """,
                        (clean_name, clean_reason, clean_phone, clean_notes, clean_state, ts),
                    )
                    record_id = cur.fetchone()[0]
                conn.commit()
        else:
            with sqlite3.connect(self.sqlite_path) as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO callbacks (
                        caller_name, reason, caller_phone, notes, schedule_state, timestamp_ist
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (clean_name, clean_reason, clean_phone, clean_notes, clean_state, ts),
                )
                conn.commit()
                record_id = cursor.lastrowid

        record: dict[str, Any] = {
            "id": record_id,
            "caller_name": clean_name,
            "reason": clean_reason,
            "caller_phone": clean_phone,
            "notes": clean_notes,
            "schedule_state": clean_state,
            "timestamp_ist": ts,
        }

        if not self.database_url:
            self._append_json(record)

        sheets_forwarded = False
        if self.google_sheets_webhook_url:
            sheets_forwarded = await self._forward_to_google_sheets(record)

        return {
            **record,
            "google_sheets_forwarded": sheets_forwarded,
        }

    def _append_json(self, record: dict[str, Any]) -> None:
        try:
            existing = json.loads(self.json_path.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = []
        except (json.JSONDecodeError, OSError):
            existing = []

        existing.append(record)
        self._write_json_atomic(existing)

    async def _forward_to_google_sheets(self, record: dict[str, Any]) -> bool:
        try:
            timeout = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(self.google_sheets_webhook_url, json=record)
                return resp.is_success
        except httpx.HTTPError:
            return False

    def list_callbacks(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent callback notes from PostgreSQL (if configured) or SQLite."""
        if self.database_url:
            import psycopg2
            from psycopg2.extras import RealDictCursor

            with psycopg2.connect(self.database_url) as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(
                        """
                        SELECT id, caller_name, reason, caller_phone, notes, schedule_state, timestamp_ist
                        FROM callbacks
                        ORDER BY id DESC
                        LIMIT %s
                        """,
                        (limit,),
                    )
                    rows = cur.fetchall()
            return [dict(row) for row in rows]

        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, caller_name, reason, caller_phone, notes, schedule_state, timestamp_ist
                FROM callbacks
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
