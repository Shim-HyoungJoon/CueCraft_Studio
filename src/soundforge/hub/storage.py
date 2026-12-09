"""SQLite WAL storage backend for the SoundForge Global Preference Hub."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from soundforge.core.models import utc_now_iso

HUB_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS hub_events (
    id                TEXT PRIMARY KEY,
    client_event_id   TEXT,
    install_hash      TEXT NOT NULL,
    event_type        TEXT NOT NULL CHECK (
                          event_type IN (
                              'preference_pair', 'edit_habit', 'pair_invalidation', 'review_signal'
                          )
                      ),
    modality          TEXT NOT NULL DEFAULT 'sfx',
    sound_category    TEXT NOT NULL DEFAULT 'general',
    style_bucket_key  TEXT NOT NULL DEFAULT '',
    genre             TEXT NOT NULL DEFAULT '',
    payload_json      TEXT NOT NULL,
    received_at       TEXT NOT NULL,
    UNIQUE(install_hash, client_event_id)
);
CREATE INDEX IF NOT EXISTS idx_hub_events_type ON hub_events(event_type, modality, received_at);
CREATE INDEX IF NOT EXISTS idx_hub_events_bucket ON hub_events(style_bucket_key, event_type);

CREATE TABLE IF NOT EXISTS hub_invalidated_pairs (
    pair_id        TEXT PRIMARY KEY,
    install_hash   TEXT NOT NULL,
    invalidated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hub_snapshots (
    version            TEXT PRIMARY KEY,
    etag               TEXT NOT NULL,
    payload_json       TEXT NOT NULL,
    total_contributors INTEGER NOT NULL DEFAULT 0,
    total_events       INTEGER NOT NULL DEFAULT 0,
    created_at         TEXT NOT NULL
);
"""


class HubStore:
    """Thread/process-safe SQLite WAL ledger for anonymized collective preference telemetry."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(HUB_SCHEMA_SQL)

    def ingest_events(
        self,
        *,
        install_hash: str,
        events: list[dict[str, Any]],
    ) -> dict[str, int]:
        """Idempotently ingest anonymized telemetry events and record pair invalidations."""
        now = utc_now_iso()
        accepted = 0
        duplicates = 0
        invalidations = 0

        with self._connect() as conn:
            for item in events:
                ev_type = str(item.get("event_type") or "")
                payload = item.get("payload") or {}
                if not isinstance(payload, dict):
                    continue
                client_ev_id = str(item.get("id") or uuid.uuid4().hex[:12])

                if ev_type == "pair_invalidation" and payload.get("pair_id"):
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO hub_invalidated_pairs (
                            pair_id, install_hash, invalidated_at
                        ) VALUES (?, ?, ?)
                        """,
                        (str(payload["pair_id"]), install_hash, now),
                    )
                    invalidations += 1

                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO hub_events (
                        id, client_event_id, install_hash, event_type, modality,
                        sound_category, style_bucket_key, genre, payload_json, received_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"hev_{uuid.uuid4().hex[:12]}",
                        client_ev_id,
                        install_hash,
                        ev_type,
                        str(payload.get("modality") or "sfx"),
                        str(payload.get("sound_category") or "general"),
                        str(payload.get("style_bucket_key") or ""),
                        str(payload.get("genre") or ""),
                        json.dumps(payload, ensure_ascii=False, sort_keys=True),
                        now,
                    ),
                )
                if cur.rowcount > 0:
                    accepted += 1
                else:
                    duplicates += 1

        return {
            "accepted": accepted,
            "duplicates": duplicates,
            "invalidations": invalidations,
        }

    def list_events(
        self, *, event_type: str | None = None, limit: int = 20000
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if event_type is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM hub_events
                    WHERE event_type = ?
                    ORDER BY received_at DESC LIMIT ?
                    """,
                    (event_type, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM hub_events ORDER BY received_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                {
                    "id": r["id"],
                    "install_hash": r["install_hash"],
                    "event_type": r["event_type"],
                    "modality": r["modality"],
                    "sound_category": r["sound_category"],
                    "style_bucket_key": r["style_bucket_key"],
                    "genre": r["genre"],
                    "payload": json.loads(r["payload_json"] or "{}"),
                    "received_at": r["received_at"],
                }
                for r in rows
            ]

    def list_invalidated_pair_ids(self) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT pair_id FROM hub_invalidated_pairs").fetchall()
            return {str(r["pair_id"]) for r in rows}

    def get_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            ev_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM hub_events").fetchone()["cnt"]
            usr_cnt = conn.execute(
                "SELECT COUNT(DISTINCT install_hash) AS cnt FROM hub_events"
            ).fetchone()["cnt"]
            return {"total_events": int(ev_cnt), "total_contributors": int(usr_cnt)}

    def save_snapshot(
        self,
        *,
        version: str,
        etag: str,
        payload: dict[str, Any],
        total_contributors: int,
        total_events: int,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO hub_snapshots (
                    version, etag, payload_json, total_contributors, total_events, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    version,
                    etag,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    total_contributors,
                    total_events,
                    now,
                ),
            )

    def get_latest_snapshot(self) -> tuple[str, str, dict[str, Any]] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT version, etag, payload_json
                FROM hub_snapshots
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            return str(row["version"]), str(row["etag"]), json.loads(row["payload_json"])
