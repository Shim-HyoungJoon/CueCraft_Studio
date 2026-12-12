"""SQLite WAL single-source-of-truth ledger and read-only manifest snapshot writer."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from soundforge.core.models import (
    AdoptionLogRecord,
    AssetRecord,
    AudioEmbeddingRecord,
    BudgetSummary,
    ClippingRun,
    EditHabitEventRecord,
    ExportRecord,
    JobRecord,
    PreferenceModelRecord,
    PreferencePairRecord,
    QAReport,
    ReferenceAnchorRecord,
    ReviewEventRecord,
    SetRecord,
    SyncOutboxRecord,
    VersionRecord,
    utc_now_iso,
)


class BudgetExceededError(RuntimeError):
    """Raised when a generation request exceeds remaining daily or session budget."""


class IdempotencyConflictError(ValueError):
    """Raised when a request_key is reused with a different payload."""


SCHEMA_VERSION = 5

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     INTEGER PRIMARY KEY,
    applied_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sets (
    id           TEXT PRIMARY KEY,
    slug         TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL DEFAULT '',
    description  TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    id                TEXT PRIMARY KEY,
    set_id            TEXT NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
    slug              TEXT NOT NULL UNIQUE,
    role              TEXT NOT NULL,
    default_rel_path  TEXT NOT NULL,
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS versions (
    id                  TEXT PRIMARY KEY,
    asset_id            TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    parent_version_id   TEXT REFERENCES versions(id),
    seq_num             INTEGER NOT NULL,
    kind                TEXT NOT NULL CHECK (kind IN ('raw', 'derived')),
    display_name        TEXT NOT NULL DEFAULT '',
    rel_path            TEXT NOT NULL,
    sha256              TEXT NOT NULL,
    codec               TEXT NOT NULL,
    channels            INTEGER NOT NULL,
    sample_rate         INTEGER NOT NULL,
    bit_depth           INTEGER,
    duration_ms         INTEGER NOT NULL,
    preset_id           TEXT,
    preset_revision     TEXT,
    bible_revision      TEXT,
    prompt              TEXT,
    provider_id         TEXT NOT NULL,
    model_id            TEXT,
    license_id          TEXT NOT NULL,
    commercial_cleared  INTEGER NOT NULL CHECK (commercial_cleared IN (0, 1)),
    terms_url           TEXT,
    terms_checked_at    TEXT,
    edit_params_json    TEXT NOT NULL DEFAULT '{}',
    candidate_group_id  TEXT,
    sound_category      TEXT NOT NULL DEFAULT 'general',
    review_status       TEXT NOT NULL DEFAULT 'unreviewed'
                        CHECK (review_status IN ('unreviewed', 'approved', 'rejected')),
    review_note         TEXT NOT NULL DEFAULT '',
    reviewed_at         TEXT,
    created_at          TEXT NOT NULL,
    UNIQUE(asset_id, seq_num)
);

CREATE TABLE IF NOT EXISTS qa_reports (
    id                           TEXT PRIMARY KEY,
    version_id                   TEXT NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    verdict                      TEXT NOT NULL
                                 CHECK (verdict IN ('pass', 'needs_review', 'blocked')),
    decode_verified              INTEGER NOT NULL CHECK (decode_verified IN (0, 1)),
    peak_dbfs                    REAL,
    true_peak_dbtp               REAL,
    lufs_i                       REAL,
    crest_factor_db              REAL,
    band_energy_json             TEXT NOT NULL DEFAULT '{}',
    spectrogram_rel_path         TEXT,
    clipping_suspected           INTEGER NOT NULL DEFAULT 0,
    inherited_clipping_warning   INTEGER NOT NULL DEFAULT 0,
    clipping_runs_json           TEXT NOT NULL DEFAULT '[]',
    leading_silence_ms           REAL,
    leading_silence_candidate_ms REAL,
    loop_seam_diff_db            REAL,
    is_all_silent                INTEGER NOT NULL DEFAULT 0,
    warnings_json                TEXT NOT NULL DEFAULT '[]',
    created_at                   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_events (
    id                           TEXT PRIMARY KEY,
    version_id                   TEXT NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    status                       TEXT NOT NULL CHECK (status IN ('approved', 'rejected')),
    note                         TEXT NOT NULL DEFAULT '',
    tags_json                    TEXT NOT NULL DEFAULT '[]',
    warnings_at_review_json      TEXT NOT NULL DEFAULT '[]',
    created_at                   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS exports (
    id              TEXT PRIMARY KEY,
    version_id      TEXT NOT NULL REFERENCES versions(id),
    asset_id        TEXT NOT NULL REFERENCES assets(id),
    target_rel_path TEXT NOT NULL,
    target_sha256   TEXT NOT NULL,
    meta_preserved  INTEGER NOT NULL CHECK (meta_preserved IN (0, 1)),
    preset_id       TEXT NOT NULL,
    exported_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exports_target_path ON exports(target_rel_path, exported_at DESC);

CREATE TABLE IF NOT EXISTS jobs (
    id              TEXT PRIMARY KEY,
    request_key     TEXT NOT NULL UNIQUE,
    quote_id        TEXT,
    provider_id     TEXT NOT NULL,
    model_id        TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (
                        status IN (
                            'quoted', 'pending', 'running', 'succeeded', 'failed', 'unknown_billing'
                        )
                    ),
    estimated_usd   REAL NOT NULL DEFAULT 0.0,
    reserved_usd    REAL NOT NULL DEFAULT 0.0,
    actual_usd      REAL,
    payload_json    TEXT NOT NULL DEFAULT '{}',
    result_json     TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS adoption_logs (
    id               TEXT PRIMARY KEY,
    set_id           TEXT REFERENCES sets(id),
    asset_id         TEXT REFERENCES assets(id),
    version_id       TEXT REFERENCES versions(id),
    adopted_in_scene INTEGER NOT NULL CHECK (adopted_in_scene IN (0, 1)),
    retained_7d      INTEGER CHECK (retained_7d IN (0, 1)),
    work_seconds     INTEGER,
    notes            TEXT NOT NULL DEFAULT '',
    recorded_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preference_pairs (
    id                  TEXT PRIMARY KEY,
    candidate_group_id  TEXT NOT NULL,
    sound_category      TEXT NOT NULL DEFAULT 'general',
    modality            TEXT NOT NULL CHECK (modality IN ('sfx', 'bgm', 'ambience')),
    winner_version_id   TEXT NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    loser_version_id    TEXT NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    winner_asset_id     TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    loser_asset_id      TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    source              TEXT NOT NULL CHECK (
                            source IN ('explicit_reject', 'implicit_sibling', 'ab_compare')
                        ),
    weight              REAL NOT NULL DEFAULT 1.0,
    winner_tags_json    TEXT NOT NULL DEFAULT '[]',
    loser_tags_json     TEXT NOT NULL DEFAULT '[]',
    qa_diff_json        TEXT NOT NULL DEFAULT '{}',
    invalidated_at      TEXT,
    created_at          TEXT NOT NULL,
    UNIQUE(candidate_group_id, winner_asset_id, loser_asset_id)
);
CREATE INDEX IF NOT EXISTS idx_pref_pairs_active
    ON preference_pairs(modality, sound_category, invalidated_at);

CREATE TABLE IF NOT EXISTS edit_habit_events (
    id                  TEXT PRIMARY KEY,
    approved_version_id TEXT NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    raw_version_id      TEXT NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    modality            TEXT NOT NULL CHECK (modality IN ('sfx', 'bgm', 'ambience')),
    sound_category      TEXT NOT NULL DEFAULT 'general',
    duration_ratio      REAL,
    applied_highpass_hz REAL,
    applied_lowpass_hz  REAL,
    applied_room_mix    REAL,
    trimmed_leading_ms  REAL,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_outbox (
    id            TEXT PRIMARY KEY,
    event_type    TEXT NOT NULL CHECK (
                      event_type IN (
                          'preference_pair', 'edit_habit', 'pair_invalidation', 'review_signal'
                      )
                  ),
    payload_json  TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    synced_at     TEXT,
    retry_count   INTEGER NOT NULL DEFAULT 0,
    last_error    TEXT
);
CREATE INDEX IF NOT EXISTS idx_sync_outbox_pending ON sync_outbox(synced_at, created_at);

CREATE TABLE IF NOT EXISTS audio_embeddings (
    id              TEXT PRIMARY KEY,
    version_id      TEXT NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
    model_key       TEXT NOT NULL,
    dim             INTEGER NOT NULL,
    vector_blob     BLOB NOT NULL,
    text_alignment  REAL,
    created_at      TEXT NOT NULL,
    UNIQUE(version_id, model_key)
);
CREATE INDEX IF NOT EXISTS idx_audio_emb_ver ON audio_embeddings(version_id, model_key);

CREATE TABLE IF NOT EXISTS reference_anchors (
    id              TEXT PRIMARY KEY,
    version_id      TEXT NOT NULL UNIQUE REFERENCES versions(id) ON DELETE CASCADE,
    modality        TEXT NOT NULL CHECK (modality IN ('sfx', 'bgm', 'ambience')),
    sound_category  TEXT NOT NULL DEFAULT 'general',
    note            TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preference_models (
    id              TEXT PRIMARY KEY,
    scope_key       TEXT NOT NULL UNIQUE,
    embedding_model TEXT NOT NULL,
    dim             INTEGER NOT NULL,
    weights_blob    BLOB NOT NULL,
    pair_count      INTEGER NOT NULL,
    cv_accuracy     REAL,
    trained_at      TEXT NOT NULL
);
"""


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class StateStore:
    """Thread/process-safe SQLite WAL ledger for a SoundForge project."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        journal_mode = os.environ.get("SOUNDFORGE_SQLITE_JOURNAL_MODE", "WAL").strip().upper()
        if journal_mode not in ("WAL", "DELETE", "TRUNCATE", "PERSIST", "MEMORY"):
            journal_mode = "WAL"
        conn.execute(f"PRAGMA journal_mode={journal_mode};")
        conn.execute("PRAGMA foreign_keys=ON;")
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
        """Create schema tables and apply idempotent column migrations."""
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Idempotent column migrations across v1 -> v2 -> v3 -> v4
            qa_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(qa_reports)").fetchall()
            }
            if "loop_seam_diff_db" not in qa_cols:
                conn.execute("ALTER TABLE qa_reports ADD COLUMN loop_seam_diff_db REAL")
            if "true_peak_dbtp" not in qa_cols:
                conn.execute("ALTER TABLE qa_reports ADD COLUMN true_peak_dbtp REAL")
            if "crest_factor_db" not in qa_cols:
                conn.execute("ALTER TABLE qa_reports ADD COLUMN crest_factor_db REAL")
            if "band_energy_json" not in qa_cols:
                conn.execute(
                    "ALTER TABLE qa_reports ADD COLUMN band_energy_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "spectrogram_rel_path" not in qa_cols:
                conn.execute("ALTER TABLE qa_reports ADD COLUMN spectrogram_rel_path TEXT")

            set_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(sets)").fetchall()
            }
            if "display_name" not in set_cols:
                conn.execute(
                    "ALTER TABLE sets ADD COLUMN display_name TEXT NOT NULL DEFAULT ''"
                )

            ver_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(versions)").fetchall()
            }
            if "candidate_group_id" not in ver_cols:
                conn.execute("ALTER TABLE versions ADD COLUMN candidate_group_id TEXT")
            if "sound_category" not in ver_cols:
                conn.execute(
                    "ALTER TABLE versions ADD COLUMN sound_category TEXT NOT NULL DEFAULT 'general'"
                )
            if "display_name" not in ver_cols:
                conn.execute(
                    "ALTER TABLE versions ADD COLUMN display_name TEXT NOT NULL DEFAULT ''"
                )

            rev_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(review_events)").fetchall()
            }
            if "tags_json" not in rev_cols:
                conn.execute(
                    "ALTER TABLE review_events ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'"
                )

            for ver_step in (2, 3, 4, SCHEMA_VERSION):
                existing = conn.execute(
                    "SELECT version FROM schema_migrations WHERE version = ?",
                    (ver_step,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                        (ver_step, utc_now_iso()),
                    )

    # ---- Sets & Assets ----

    def get_or_create_set(
        self, slug: str, description: str = "", display_name: str = ""
    ) -> SetRecord:
        clean_display = " ".join(display_name.strip().split())[:100]
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sets WHERE slug = ?", (slug,)).fetchone()
            if row is not None:
                rec = SetRecord(**dict(row))
                if clean_display and not rec.display_name:
                    conn.execute(
                        "UPDATE sets SET display_name = ? WHERE id = ?",
                        (clean_display, rec.id),
                    )
                    rec = rec.model_copy(update={"display_name": clean_display})
                return rec
            record = SetRecord(
                id=_new_id("set"),
                slug=slug,
                display_name=clean_display,
                description=description,
                created_at=utc_now_iso(),
            )
            conn.execute(
                """
                INSERT INTO sets (id, slug, display_name, description, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.slug,
                    record.display_name,
                    record.description,
                    record.created_at,
                ),
            )
            return record

    def rename_set(self, slug: str, display_name: str) -> SetRecord:
        clean = " ".join(display_name.strip().split())[:100]
        if not clean:
            raise ValueError("이름을 입력해주세요.")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sets WHERE slug = ?", (slug,)).fetchone()
            if row is None:
                raise KeyError(f"Set '{slug}' not found.")
            conn.execute("UPDATE sets SET display_name = ? WHERE id = ?", (clean, row["id"]))
            updated = conn.execute("SELECT * FROM sets WHERE id = ?", (row["id"],)).fetchone()
            assert updated is not None
            return SetRecord(**dict(updated))

    def get_or_create_asset(
        self,
        *,
        set_id: str,
        slug: str,
        role: str,
        default_rel_path: str,
    ) -> AssetRecord:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM assets WHERE slug = ?", (slug,)).fetchone()
            if row is not None:
                if row["set_id"] != set_id:
                    raise ValueError(
                        f"Asset '{slug}' already belongs to a different set (id={row['set_id']})."
                    )
                return AssetRecord(**dict(row))
            record = AssetRecord(
                id=_new_id("ast"),
                set_id=set_id,
                slug=slug,
                role=role,
                default_rel_path=default_rel_path,
                created_at=utc_now_iso(),
            )
            conn.execute(
                """
                INSERT INTO assets (id, set_id, slug, role, default_rel_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.set_id,
                    record.slug,
                    record.role,
                    record.default_rel_path,
                    record.created_at,
                ),
            )
            return record

    def get_asset(self, asset_id_or_slug: str) -> AssetRecord:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM assets WHERE id = ? OR slug = ?",
                (asset_id_or_slug, asset_id_or_slug),
            ).fetchone()
            if row is None:
                raise KeyError(f"Asset '{asset_id_or_slug}' not found.")
            return AssetRecord(**dict(row))

    # ---- Versions ----

    @staticmethod
    def _row_to_version(row: sqlite3.Row) -> VersionRecord:
        keys = set(row.keys())
        return VersionRecord(
            id=row["id"],
            asset_id=row["asset_id"],
            parent_version_id=row["parent_version_id"],
            seq_num=row["seq_num"],
            kind=row["kind"],
            display_name=(row["display_name"] or "") if "display_name" in keys else "",
            rel_path=row["rel_path"],
            sha256=row["sha256"],
            codec=row["codec"],
            channels=row["channels"],
            sample_rate=row["sample_rate"],
            bit_depth=row["bit_depth"],
            duration_ms=row["duration_ms"],
            preset_id=row["preset_id"],
            preset_revision=row["preset_revision"],
            bible_revision=row["bible_revision"],
            prompt=row["prompt"],
            provider_id=row["provider_id"],
            model_id=row["model_id"],
            license_id=row["license_id"],
            commercial_cleared=bool(row["commercial_cleared"]),
            terms_url=row["terms_url"],
            terms_checked_at=row["terms_checked_at"],
            edit_params=json.loads(row["edit_params_json"] or "{}"),
            candidate_group_id=(
                row["candidate_group_id"] if "candidate_group_id" in keys else None
            ),
            sound_category=(
                (row["sound_category"] or "general") if "sound_category" in keys else "general"
            ),
            review_status=row["review_status"],
            review_note=row["review_note"],
            reviewed_at=row["reviewed_at"],
            created_at=row["created_at"],
        )

    def next_version_seq(self, asset_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq_num), 0) AS max_seq FROM versions WHERE asset_id = ?",
                (asset_id,),
            ).fetchone()
            return int(row["max_seq"]) + 1

    def insert_version(self, version: VersionRecord) -> VersionRecord:
        """Insert a new version. Always enforces review_status='unreviewed' (no inheritance)."""
        enforced = version.model_copy(
            update={"review_status": "unreviewed", "review_note": "", "reviewed_at": None}
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO versions (
                    id, asset_id, parent_version_id, seq_num, kind, display_name, rel_path, sha256,
                    codec, channels, sample_rate, bit_depth, duration_ms,
                    preset_id, preset_revision, bible_revision, prompt,
                    provider_id, model_id, license_id, commercial_cleared,
                    terms_url, terms_checked_at, edit_params_json,
                    candidate_group_id, sound_category,
                    review_status, review_note, reviewed_at, created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?
                )
                """,
                (
                    enforced.id,
                    enforced.asset_id,
                    enforced.parent_version_id,
                    enforced.seq_num,
                    enforced.kind,
                    enforced.display_name or "",
                    enforced.rel_path,
                    enforced.sha256,
                    enforced.codec,
                    enforced.channels,
                    enforced.sample_rate,
                    enforced.bit_depth,
                    enforced.duration_ms,
                    enforced.preset_id,
                    enforced.preset_revision,
                    enforced.bible_revision,
                    enforced.prompt,
                    enforced.provider_id,
                    enforced.model_id,
                    enforced.license_id,
                    1 if enforced.commercial_cleared else 0,
                    enforced.terms_url,
                    enforced.terms_checked_at,
                    json.dumps(enforced.edit_params, ensure_ascii=False, sort_keys=True),
                    enforced.candidate_group_id,
                    enforced.sound_category or "general",
                    enforced.review_status,
                    enforced.review_note,
                    enforced.reviewed_at,
                    enforced.created_at,
                ),
            )
        return enforced

    def rename_version(self, version_id: str, display_name: str) -> VersionRecord:
        clean = " ".join(display_name.strip().split())[:100]
        if not clean:
            raise ValueError("이름을 입력해주세요.")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM versions WHERE id = ?", (version_id,)).fetchone()
            if row is None:
                raise KeyError(f"Version '{version_id}' not found.")
            conn.execute(
                "UPDATE versions SET display_name = ? WHERE id = ?",
                (clean, version_id),
            )
            updated = conn.execute("SELECT * FROM versions WHERE id = ?", (version_id,)).fetchone()
            assert updated is not None
            return self._row_to_version(updated)

    def get_version(self, version_id: str) -> VersionRecord:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM versions WHERE id = ?", (version_id,)).fetchone()
            if row is None:
                raise KeyError(f"Version '{version_id}' not found.")
            return self._row_to_version(row)

    def get_version_ancestors(self, version_id: str) -> list[VersionRecord]:
        """Return ancestor chain [parent, grandparent, ..., root] excluding version_id itself."""
        ancestors: list[VersionRecord] = []
        seen: set[str] = {version_id}
        current = self.get_version(version_id)
        while current.parent_version_id:
            pid = current.parent_version_id
            if pid in seen:
                break
            seen.add(pid)
            parent = self.get_version(pid)
            ancestors.append(parent)
            current = parent
        return ancestors

    @staticmethod
    def _is_auto_game_spec_edit_params(edit_params: dict[str, Any]) -> bool:
        """Return True if edit_params came from automatic preset conversion (not a manual edit)."""
        if not edit_params:
            return False
        if edit_params.get("auto_game_spec") is True:
            return True
        if not edit_params.get("attenuate_peak_to_preset"):
            return False
        manual_keys = (
            "start_ms",
            "end_ms",
            "fade_in_ms",
            "fade_out_ms",
            "explicit_gain_db",
            "eq_low_db",
            "eq_mid_db",
            "eq_high_db",
            "highpass_hz",
            "lowpass_hz",
            "comp_ratio",
            "deharsh_amount",
            "room_mix",
            "use_loudnorm",
        )
        return all(not edit_params.get(k) for k in manual_keys)

    def delete_version(self, version_id: str) -> dict[str, Any]:
        """Atomically delete a version (re-linking children & pruning empty asset/set)."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, asset_id, parent_version_id, kind, rel_path, edit_params_json
                FROM versions
                WHERE id = ?
                """,
                (version_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Version '{version_id}' not found.")

            asset_id = str(row["asset_id"])
            parent_id = row["parent_version_id"]
            kind = str(row["kind"])
            try:
                edit_params = json.loads(row["edit_params_json"] or "{}")
            except Exception:
                edit_params = {}

            child_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM versions WHERE parent_version_id = ?",
                    (version_id,),
                ).fetchone()[0]
            )
            asset_row = conn.execute(
                "SELECT set_id, slug FROM assets WHERE id = ?", (asset_id,)
            ).fetchone()
            set_id = str(asset_row["set_id"]) if asset_row is not None else None

            deleted_ids: list[str] = [version_id]
            rel_paths: list[str] = []
            if row["rel_path"]:
                rel_paths.append(str(row["rel_path"]))
            for qr in conn.execute(
                "SELECT spectrogram_rel_path FROM qa_reports WHERE version_id = ?",
                (version_id,),
            ).fetchall():
                if qr["spectrogram_rel_path"]:
                    rel_paths.append(str(qr["spectrogram_rel_path"]))

            # Unlink non-cascading foreign keys safely before deleting the version row
            conn.execute(
                "UPDATE versions SET parent_version_id = ? WHERE parent_version_id = ?",
                (parent_id, version_id),
            )
            conn.execute("DELETE FROM exports WHERE version_id = ?", (version_id,))
            conn.execute(
                "UPDATE adoption_logs SET version_id = NULL WHERE version_id = ?",
                (version_id,),
            )
            conn.execute("DELETE FROM versions WHERE id = ?", (version_id,))

            # If deleting an auto-converted game-spec version with no manual edits underneath,
            # also clean up its hidden raw parent so it does not reappear as a ghost item.
            if (
                kind == "derived"
                and parent_id is not None
                and child_count == 0
                and self._is_auto_game_spec_edit_params(edit_params)
            ):
                p_row = conn.execute(
                    "SELECT id, kind, parent_version_id, rel_path FROM versions WHERE id = ?",
                    (parent_id,),
                ).fetchone()
                if (
                    p_row is not None
                    and p_row["kind"] == "raw"
                    and p_row["parent_version_id"] is None
                ):
                    rem_parent_children = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM versions WHERE parent_version_id = ?",
                            (parent_id,),
                        ).fetchone()[0]
                    )
                    if rem_parent_children == 0:
                        if p_row["rel_path"]:
                            rel_paths.append(str(p_row["rel_path"]))
                        for qr in conn.execute(
                            "SELECT spectrogram_rel_path FROM qa_reports WHERE version_id = ?",
                            (parent_id,),
                        ).fetchall():
                            if qr["spectrogram_rel_path"]:
                                rel_paths.append(str(qr["spectrogram_rel_path"]))
                        conn.execute("DELETE FROM exports WHERE version_id = ?", (parent_id,))
                        conn.execute(
                            "UPDATE adoption_logs SET version_id = NULL WHERE version_id = ?",
                            (parent_id,),
                        )
                        conn.execute("DELETE FROM versions WHERE id = ?", (parent_id,))
                        deleted_ids.append(str(parent_id))

            # Prune empty asset & empty set so sidebar stays clean
            pruned_asset = False
            pruned_set = False
            rem_vers = int(
                conn.execute(
                    "SELECT COUNT(*) FROM versions WHERE asset_id = ?", (asset_id,)
                ).fetchone()[0]
            )
            if rem_vers == 0:
                conn.execute("DELETE FROM exports WHERE asset_id = ?", (asset_id,))
                conn.execute(
                    "UPDATE adoption_logs SET asset_id = NULL WHERE asset_id = ?",
                    (asset_id,),
                )
                conn.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
                pruned_asset = True
                if set_id is not None:
                    rem_assets = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM assets WHERE set_id = ?", (set_id,)
                        ).fetchone()[0]
                    )
                    if rem_assets == 0:
                        conn.execute(
                            "UPDATE adoption_logs SET set_id = NULL WHERE set_id = ?",
                            (set_id,),
                        )
                        conn.execute("DELETE FROM sets WHERE id = ?", (set_id,))
                        pruned_set = True

            return {
                "deleted_version_ids": deleted_ids,
                "deleted_count": len(deleted_ids),
                "removed_rel_paths": rel_paths,
                "pruned_asset": pruned_asset,
                "pruned_set": pruned_set,
            }

    def delete_set(self, set_slug: str) -> dict[str, Any]:
        """Atomically delete an entire sound set and all of its assets/versions."""
        with self._connect() as conn:
            set_row = conn.execute(
                "SELECT id, slug FROM sets WHERE slug = ?", (set_slug,)
            ).fetchone()
            if set_row is None:
                raise KeyError(f"Set '{set_slug}' not found.")
            set_id = str(set_row["id"])

            asset_rows = conn.execute(
                "SELECT id FROM assets WHERE set_id = ?", (set_id,)
            ).fetchall()
            asset_ids = [str(r["id"]) for r in asset_rows]

            ver_ids: list[str] = []
            rel_paths: list[str] = []
            if asset_ids:
                a_ph = ",".join("?" for _ in asset_ids)
                ver_rows = conn.execute(
                    f"SELECT id, rel_path FROM versions WHERE asset_id IN ({a_ph})",
                    asset_ids,
                ).fetchall()
                ver_ids = [str(r["id"]) for r in ver_rows]
                rel_paths.extend(str(r["rel_path"]) for r in ver_rows if r["rel_path"])

            if ver_ids:
                v_ph = ",".join("?" for _ in ver_ids)
                for qr in conn.execute(
                    f"SELECT spectrogram_rel_path FROM qa_reports WHERE version_id IN ({v_ph})",
                    ver_ids,
                ).fetchall():
                    if qr["spectrogram_rel_path"]:
                        rel_paths.append(str(qr["spectrogram_rel_path"]))

                conn.execute(
                    f"UPDATE versions SET parent_version_id = NULL "
                    f"WHERE id IN ({v_ph}) OR parent_version_id IN ({v_ph})",
                    [*ver_ids, *ver_ids],
                )
                conn.execute(f"DELETE FROM exports WHERE version_id IN ({v_ph})", ver_ids)
                conn.execute(
                    f"UPDATE adoption_logs SET version_id = NULL WHERE version_id IN ({v_ph})",
                    ver_ids,
                )

            if asset_ids:
                a_ph = ",".join("?" for _ in asset_ids)
                conn.execute(f"DELETE FROM exports WHERE asset_id IN ({a_ph})", asset_ids)
                conn.execute(
                    f"UPDATE adoption_logs SET asset_id = NULL WHERE asset_id IN ({a_ph})",
                    asset_ids,
                )

            conn.execute("UPDATE adoption_logs SET set_id = NULL WHERE set_id = ?", (set_id,))
            conn.execute("DELETE FROM sets WHERE id = ?", (set_id,))

            return {
                "set_slug": set_slug,
                "deleted_version_ids": ver_ids,
                "deleted_count": len(ver_ids),
                "removed_rel_paths": rel_paths,
            }

    # ---- QA Reports ----

    @staticmethod
    def _row_to_qa(row: sqlite3.Row) -> QAReport:
        runs = [ClippingRun.model_validate(item) for item in json.loads(row["clipping_runs_json"])]
        keys = set(row.keys())
        band_raw = row["band_energy_json"] if "band_energy_json" in keys else "{}"
        return QAReport(
            id=row["id"],
            version_id=row["version_id"],
            verdict=row["verdict"],
            decode_verified=bool(row["decode_verified"]),
            peak_dbfs=row["peak_dbfs"],
            true_peak_dbtp=row["true_peak_dbtp"] if "true_peak_dbtp" in keys else None,
            lufs_i=row["lufs_i"],
            crest_factor_db=row["crest_factor_db"] if "crest_factor_db" in keys else None,
            band_energy_db=json.loads(band_raw or "{}"),
            spectrogram_rel_path=(
                row["spectrogram_rel_path"] if "spectrogram_rel_path" in keys else None
            ),
            clipping_suspected=bool(row["clipping_suspected"]),
            inherited_clipping_warning=bool(row["inherited_clipping_warning"]),
            clipping_runs=runs,
            leading_silence_ms=row["leading_silence_ms"],
            leading_silence_candidate_ms=row["leading_silence_candidate_ms"],
            loop_seam_diff_db=row["loop_seam_diff_db"],
            is_all_silent=bool(row["is_all_silent"]),
            warnings=json.loads(row["warnings_json"] or "[]"),
            created_at=row["created_at"],
        )

    def insert_qa_report(self, report: QAReport) -> QAReport:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO qa_reports (
                    id, version_id, verdict, decode_verified, peak_dbfs, true_peak_dbtp, lufs_i,
                    crest_factor_db, band_energy_json, spectrogram_rel_path,
                    clipping_suspected, inherited_clipping_warning, clipping_runs_json,
                    leading_silence_ms, leading_silence_candidate_ms, loop_seam_diff_db,
                    is_all_silent, warnings_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.id,
                    report.version_id,
                    report.verdict,
                    1 if report.decode_verified else 0,
                    report.peak_dbfs,
                    report.true_peak_dbtp,
                    report.lufs_i,
                    report.crest_factor_db,
                    json.dumps(report.band_energy_db, ensure_ascii=False, sort_keys=True),
                    report.spectrogram_rel_path,
                    1 if report.clipping_suspected else 0,
                    1 if report.inherited_clipping_warning else 0,
                    json.dumps([r.model_dump(mode="json") for r in report.clipping_runs]),
                    report.leading_silence_ms,
                    report.leading_silence_candidate_ms,
                    report.loop_seam_diff_db,
                    1 if report.is_all_silent else 0,
                    json.dumps(report.warnings, ensure_ascii=False),
                    report.created_at,
                ),
            )
        return report

    def update_qa_spectrogram(self, qa_id: str, spectrogram_rel_path: str) -> None:
        """Attach a rendered spectrogram PNG relative path to an existing QA report."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE qa_reports SET spectrogram_rel_path = ? WHERE id = ?",
                (spectrogram_rel_path, qa_id),
            )

    def get_latest_qa_report(self, version_id: str) -> QAReport | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM qa_reports
                WHERE version_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (version_id,),
            ).fetchone()
            return self._row_to_qa(row) if row is not None else None

    def has_ancestor_clipping_warning(self, parent_version_id: str | None) -> bool:
        """Check whether parent or any ancestor had clipping_suspected or inherited warning."""
        if not parent_version_id:
            return False
        chain = [
            self.get_version(parent_version_id),
            *self.get_version_ancestors(parent_version_id),
        ]
        for ancestor in chain:
            qa = self.get_latest_qa_report(ancestor.id)
            if qa and (qa.clipping_suspected or qa.inherited_clipping_warning):
                return True
        return False

    # ---- Reviews ----

    def record_review(
        self,
        *,
        version_id: str,
        status: str,
        note: str = "",
        tags: list[str] | None = None,
        warnings_at_review: list[str] | None = None,
    ) -> tuple[VersionRecord, ReviewEventRecord]:
        if status not in ("approved", "rejected"):
            raise ValueError(f"Review status must be 'approved' or 'rejected', got '{status}'.")
        now = utc_now_iso()
        warnings_list = list(warnings_at_review or [])
        tags_list = list(tags or [])
        event = ReviewEventRecord(
            id=_new_id("rev"),
            version_id=version_id,
            status=status,  # type: ignore[arg-type]
            note=note,
            tags=tags_list,
            warnings_at_review=warnings_list,
            created_at=now,
        )
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM versions WHERE id = ?", (version_id,)
            ).fetchone()
            if existing is None:
                raise KeyError(f"Version '{version_id}' not found.")
            conn.execute(
                """
                UPDATE versions
                SET review_status = ?, review_note = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (status, note, now, version_id),
            )
            conn.execute(
                """
                INSERT INTO review_events (
                    id, version_id, status, note, tags_json, warnings_at_review_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.version_id,
                    event.status,
                    event.note,
                    json.dumps(event.tags, ensure_ascii=False),
                    json.dumps(event.warnings_at_review, ensure_ascii=False),
                    event.created_at,
                ),
            )
            updated_row = conn.execute(
                "SELECT * FROM versions WHERE id = ?", (version_id,)
            ).fetchone()
            return self._row_to_version(updated_row), event

    # ---- Exports ----

    def get_latest_export_for_path(self, target_rel_path: str) -> ExportRecord | None:
        normalized = target_rel_path.replace("\\", "/")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM exports
                WHERE target_rel_path = ?
                ORDER BY exported_at DESC, rowid DESC
                LIMIT 1
                """,
                (normalized,),
            ).fetchone()
            if row is None:
                return None
            return ExportRecord(
                id=row["id"],
                version_id=row["version_id"],
                asset_id=row["asset_id"],
                target_rel_path=row["target_rel_path"],
                target_sha256=row["target_sha256"],
                meta_preserved=bool(row["meta_preserved"]),
                preset_id=row["preset_id"],
                exported_at=row["exported_at"],
            )

    def insert_export(self, record: ExportRecord) -> ExportRecord:
        normalized = record.model_copy(
            update={"target_rel_path": record.target_rel_path.replace("\\", "/")}
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO exports (
                    id, version_id, asset_id, target_rel_path, target_sha256,
                    meta_preserved, preset_id, exported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized.id,
                    normalized.version_id,
                    normalized.asset_id,
                    normalized.target_rel_path,
                    normalized.target_sha256,
                    1 if normalized.meta_preserved else 0,
                    normalized.preset_id,
                    normalized.exported_at,
                ),
            )
        return normalized

    def list_latest_exports(self) -> list[ExportRecord]:
        """Return the most recent export record for each distinct target_rel_path."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.*
                FROM exports e
                INNER JOIN (
                    SELECT target_rel_path, MAX(rowid) AS max_rowid
                    FROM exports
                    GROUP BY target_rel_path
                ) latest ON e.rowid = latest.max_rowid
                ORDER BY e.target_rel_path ASC
                """
            ).fetchall()
            return [
                ExportRecord(
                    id=r["id"],
                    version_id=r["version_id"],
                    asset_id=r["asset_id"],
                    target_rel_path=r["target_rel_path"],
                    target_sha256=r["target_sha256"],
                    meta_preserved=bool(r["meta_preserved"]),
                    preset_id=r["preset_id"],
                    exported_at=r["exported_at"],
                )
                for r in rows
            ]

    # ---- Jobs, Quotes & Atomic Budget Reservation ----

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            id=row["id"],
            request_key=row["request_key"],
            quote_id=row["quote_id"],
            provider_id=row["provider_id"],
            model_id=row["model_id"],
            status=row["status"],
            estimated_usd=float(row["estimated_usd"]),
            reserved_usd=float(row["reserved_usd"]),
            actual_usd=None if row["actual_usd"] is None else float(row["actual_usd"]),
            payload=json.loads(row["payload_json"] or "{}"),
            result=json.loads(row["result_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_budget_summary(
        self,
        *,
        daily_limit_usd: float,
        session_limit_usd: float,
        day_start_iso: str,
    ) -> BudgetSummary:
        with self._connect() as conn:
            spent_row = conn.execute(
                """
                SELECT COALESCE(SUM(COALESCE(actual_usd, 0.0)), 0.0) AS total
                FROM jobs
                WHERE created_at >= ?
                  AND status IN ('succeeded', 'failed', 'unknown_billing')
                """,
                (day_start_iso,),
            ).fetchone()
            reserved_row = conn.execute(
                """
                SELECT COALESCE(SUM(reserved_usd), 0.0) AS total
                FROM jobs
                WHERE status IN ('pending', 'running', 'unknown_billing')
                """
            ).fetchone()
            spent = round(float(spent_row["total"]), 6)
            reserved = round(float(reserved_row["total"]), 6)
            remaining = round(max(0.0, daily_limit_usd - spent - reserved), 6)
            return BudgetSummary(
                daily_limit_usd=daily_limit_usd,
                session_limit_usd=session_limit_usd,
                spent_today_usd=spent,
                reserved_pending_usd=reserved,
                remaining_daily_usd=remaining,
            )

    def create_quote_job(
        self,
        *,
        quote_id: str,
        provider_id: str,
        model_id: str,
        estimated_usd: float,
        payload: dict[str, Any],
    ) -> JobRecord:
        now = utc_now_iso()
        job = JobRecord(
            id=_new_id("job"),
            request_key=f"quote:{quote_id}",
            quote_id=quote_id,
            provider_id=provider_id,
            model_id=model_id,
            status="quoted",
            estimated_usd=estimated_usd,
            reserved_usd=0.0,
            actual_usd=None,
            payload=payload,
            result={},
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, request_key, quote_id, provider_id, model_id, status,
                    estimated_usd, reserved_usd, actual_usd, payload_json, result_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.request_key,
                    job.quote_id,
                    job.provider_id,
                    job.model_id,
                    job.status,
                    job.estimated_usd,
                    job.reserved_usd,
                    job.actual_usd,
                    json.dumps(job.payload, ensure_ascii=False, sort_keys=True),
                    "{}",
                    job.created_at,
                    job.updated_at,
                ),
            )
        return job

    def get_job(self, job_id_or_quote_id: str) -> JobRecord:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE id = ? OR quote_id = ?
                ORDER BY CASE WHEN status = 'quoted' THEN 1 ELSE 0 END, created_at DESC
                LIMIT 1
                """,
                (job_id_or_quote_id, job_id_or_quote_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Job or quote '{job_id_or_quote_id}' not found.")
            return self._row_to_job(row)

    def get_quote(self, quote_id: str) -> JobRecord:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE quote_id = ? AND status = 'quoted' LIMIT 1",
                (quote_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Quote '{quote_id}' not found.")
            return self._row_to_job(row)

    def reserve_job_atomic(
        self,
        *,
        request_key: str,
        quote_id: str | None,
        provider_id: str,
        model_id: str,
        estimated_usd: float,
        daily_limit_usd: float,
        session_limit_usd: float,
        day_start_iso: str,
        payload: dict[str, Any],
    ) -> tuple[JobRecord, bool]:
        """Atomically check idempotency and reserve budget before external generation calls.

        Returns (job_record, was_replayed).
        """
        payload_serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        journal_mode = os.environ.get("SOUNDFORGE_SQLITE_JOURNAL_MODE", "WAL").strip().upper()
        if journal_mode not in ("WAL", "DELETE", "TRUNCATE", "PERSIST", "MEMORY"):
            journal_mode = "WAL"
        conn.execute(f"PRAGMA journal_mode={journal_mode};")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM jobs WHERE request_key = ?", (request_key,)
            ).fetchone()
            if existing is not None:
                if existing["payload_json"] != payload_serialized:
                    raise IdempotencyConflictError(
                        f"request_key '{request_key}' was already used with a different payload."
                    )
                conn.execute("COMMIT")
                return self._row_to_job(existing), True

            spent_row = conn.execute(
                """
                SELECT COALESCE(SUM(COALESCE(actual_usd, 0.0)), 0.0) AS total
                FROM jobs
                WHERE created_at >= ?
                  AND status IN ('succeeded', 'failed', 'unknown_billing')
                """,
                (day_start_iso,),
            ).fetchone()
            reserved_row = conn.execute(
                """
                SELECT COALESCE(SUM(reserved_usd), 0.0) AS total
                FROM jobs
                WHERE status IN ('pending', 'running', 'unknown_billing')
                """
            ).fetchone()
            spent = float(spent_row["total"])
            reserved = float(reserved_row["total"])

            if estimated_usd > session_limit_usd + 1e-9:
                raise BudgetExceededError(
                    f"Estimated cost ${estimated_usd:.4f} exceeds session limit "
                    f"${session_limit_usd:.4f}."
                )
            if spent + reserved + estimated_usd > daily_limit_usd + 1e-9:
                remaining = max(0.0, daily_limit_usd - spent - reserved)
                raise BudgetExceededError(
                    f"Estimated cost ${estimated_usd:.4f} exceeds remaining daily budget "
                    f"${remaining:.4f} (limit=${daily_limit_usd:.4f}, spent=${spent:.4f}, "
                    f"reserved=${reserved:.4f})."
                )

            now = utc_now_iso()
            job = JobRecord(
                id=_new_id("job"),
                request_key=request_key,
                quote_id=quote_id,
                provider_id=provider_id,
                model_id=model_id,
                status="running",
                estimated_usd=estimated_usd,
                reserved_usd=estimated_usd,
                actual_usd=None,
                payload=payload,
                result={},
                created_at=now,
                updated_at=now,
            )
            conn.execute(
                """
                INSERT INTO jobs (
                    id, request_key, quote_id, provider_id, model_id, status,
                    estimated_usd, reserved_usd, actual_usd, payload_json, result_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.request_key,
                    job.quote_id,
                    job.provider_id,
                    job.model_id,
                    job.status,
                    job.estimated_usd,
                    job.reserved_usd,
                    job.actual_usd,
                    payload_serialized,
                    "{}",
                    job.created_at,
                    job.updated_at,
                ),
            )
            conn.execute("COMMIT")
            return job, False
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def finalize_job(
        self,
        job_id: str,
        *,
        status: str,
        actual_usd: float | None,
        reserved_usd: float,
        result: dict[str, Any],
    ) -> JobRecord:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, actual_usd = ?, reserved_usd = ?, result_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    actual_usd,
                    reserved_usd,
                    json.dumps(result, ensure_ascii=False),
                    now,
                    job_id,
                ),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_job(row)

    def list_jobs(self, limit: int = 30) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_job(r) for r in rows]

    # ---- Adoption Logs ----

    def record_adoption(
        self,
        *,
        set_id: str | None = None,
        asset_id: str | None = None,
        version_id: str | None = None,
        adopted_in_scene: bool,
        retained_7d: bool | None = None,
        work_seconds: int | None = None,
        notes: str = "",
    ) -> AdoptionLogRecord:
        record = AdoptionLogRecord(
            id=_new_id("adp"),
            set_id=set_id,
            asset_id=asset_id,
            version_id=version_id,
            adopted_in_scene=adopted_in_scene,
            retained_7d=retained_7d,
            work_seconds=work_seconds,
            notes=notes,
            recorded_at=utc_now_iso(),
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO adoption_logs (
                    id, set_id, asset_id, version_id, adopted_in_scene,
                    retained_7d, work_seconds, notes, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.set_id,
                    record.asset_id,
                    record.version_id,
                    1 if record.adopted_in_scene else 0,
                    None if record.retained_7d is None else (1 if record.retained_7d else 0),
                    record.work_seconds,
                    record.notes,
                    record.recorded_at,
                ),
            )
        return record

    # ---- Preference Pairs, Edit Habits & Hub Sync Outbox (Step 1) ----

    def get_latest_version_per_asset_in_group(
        self, candidate_group_id: str
    ) -> dict[str, tuple[VersionRecord, AssetRecord]]:
        """Return representative version per asset sharing candidate_group_id.

        Prefers the most recent reviewed version (approved/rejected) of each asset,
        falling back to the latest seq_num version.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT v.*, a.id AS a_id, a.set_id AS a_set_id, a.slug AS a_slug,
                       a.role AS a_role, a.default_rel_path AS a_default_rel_path,
                       a.created_at AS a_created_at
                FROM versions v
                INNER JOIN assets a ON a.id = v.asset_id
                WHERE v.candidate_group_id = ?
                ORDER BY v.asset_id ASC,
                         CASE
                             WHEN v.review_status IN ('approved', 'rejected') THEN 1
                             ELSE 0
                         END DESC,
                         v.seq_num DESC
                """,
                (candidate_group_id,),
            ).fetchall()

        result: dict[str, tuple[VersionRecord, AssetRecord]] = {}
        for row in rows:
            aid = row["asset_id"]
            if aid in result:
                continue
            ver = self._row_to_version(row)
            asset = AssetRecord(
                id=row["a_id"],
                set_id=row["a_set_id"],
                slug=row["a_slug"],
                role=row["a_role"],
                default_rel_path=row["a_default_rel_path"],
                created_at=row["a_created_at"],
            )
            result[aid] = (ver, asset)
        return result

    def get_latest_review_tags_for_version(self, version_id: str) -> list[str]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT tags_json FROM review_events
                WHERE version_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (version_id,),
            ).fetchone()
            if row is None:
                return []
            return list(json.loads(row["tags_json"] or "[]"))

    @staticmethod
    def _row_to_preference_pair(row: sqlite3.Row) -> PreferencePairRecord:
        return PreferencePairRecord(
            id=row["id"],
            candidate_group_id=row["candidate_group_id"],
            sound_category=row["sound_category"],
            modality=row["modality"],
            winner_version_id=row["winner_version_id"],
            loser_version_id=row["loser_version_id"],
            winner_asset_id=row["winner_asset_id"],
            loser_asset_id=row["loser_asset_id"],
            source=row["source"],
            weight=float(row["weight"]),
            winner_tags=json.loads(row["winner_tags_json"] or "[]"),
            loser_tags=json.loads(row["loser_tags_json"] or "[]"),
            qa_diff=json.loads(row["qa_diff_json"] or "{}"),
            invalidated_at=row["invalidated_at"],
            created_at=row["created_at"],
        )

    def upsert_preference_pair(self, record: PreferencePairRecord) -> PreferencePairRecord:
        """Insert or upgrade a pairwise preference record (implicit -> explicit_reject)."""
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT * FROM preference_pairs
                WHERE candidate_group_id = ? AND winner_asset_id = ? AND loser_asset_id = ?
                """,
                (record.candidate_group_id, record.winner_asset_id, record.loser_asset_id),
            ).fetchone()
            if existing is not None:
                # Preserve existing id and upgrade source/weight/tags cleanly
                eff_id = existing["id"]
                conn.execute(
                    """
                    UPDATE preference_pairs
                    SET sound_category = ?, modality = ?,
                        winner_version_id = ?, loser_version_id = ?,
                        source = ?, weight = ?,
                        winner_tags_json = ?, loser_tags_json = ?,
                        qa_diff_json = ?, invalidated_at = NULL
                    WHERE id = ?
                    """,
                    (
                        record.sound_category,
                        record.modality,
                        record.winner_version_id,
                        record.loser_version_id,
                        record.source,
                        record.weight,
                        json.dumps(record.winner_tags, ensure_ascii=False),
                        json.dumps(record.loser_tags, ensure_ascii=False),
                        json.dumps(record.qa_diff, ensure_ascii=False, sort_keys=True),
                        eff_id,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM preference_pairs WHERE id = ?", (eff_id,)
                ).fetchone()
                return self._row_to_preference_pair(row)

            conn.execute(
                """
                INSERT INTO preference_pairs (
                    id, candidate_group_id, sound_category, modality,
                    winner_version_id, loser_version_id, winner_asset_id, loser_asset_id,
                    source, weight, winner_tags_json, loser_tags_json,
                    qa_diff_json, invalidated_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.candidate_group_id,
                    record.sound_category,
                    record.modality,
                    record.winner_version_id,
                    record.loser_version_id,
                    record.winner_asset_id,
                    record.loser_asset_id,
                    record.source,
                    record.weight,
                    json.dumps(record.winner_tags, ensure_ascii=False),
                    json.dumps(record.loser_tags, ensure_ascii=False),
                    json.dumps(record.qa_diff, ensure_ascii=False, sort_keys=True),
                    record.invalidated_at,
                    record.created_at,
                ),
            )
            return record

    def invalidate_implicit_pairs_for_winner(
        self, candidate_group_id: str, newly_approved_asset_id: str
    ) -> list[str]:
        """Co-winner guard: invalidate prior implicit_sibling pairs where this asset was loser."""
        now = utc_now_iso()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id FROM preference_pairs
                WHERE candidate_group_id = ?
                  AND loser_asset_id = ?
                  AND source = 'implicit_sibling'
                  AND invalidated_at IS NULL
                """,
                (candidate_group_id, newly_approved_asset_id),
            ).fetchall()
            ids = [str(r["id"]) for r in rows]
            if ids:
                conn.execute(
                    """
                    UPDATE preference_pairs
                    SET invalidated_at = ?
                    WHERE candidate_group_id = ?
                      AND loser_asset_id = ?
                      AND source = 'implicit_sibling'
                      AND invalidated_at IS NULL
                    """,
                    (now, candidate_group_id, newly_approved_asset_id),
                )
            return ids

    def list_preference_pairs(
        self,
        *,
        active_only: bool = True,
        modality: str | None = None,
        limit: int = 500,
    ) -> list[PreferencePairRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if active_only:
            clauses.append("invalidated_at IS NULL")
        if modality is not None:
            clauses.append("modality = ?")
            params.append(modality)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM preference_pairs {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_preference_pair(r) for r in rows]

    def insert_edit_habit(self, record: EditHabitEventRecord) -> EditHabitEventRecord:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO edit_habit_events (
                    id, approved_version_id, raw_version_id, modality, sound_category,
                    duration_ratio, applied_highpass_hz, applied_lowpass_hz,
                    applied_room_mix, trimmed_leading_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.approved_version_id,
                    record.raw_version_id,
                    record.modality,
                    record.sound_category,
                    record.duration_ratio,
                    record.applied_highpass_hz,
                    record.applied_lowpass_hz,
                    record.applied_room_mix,
                    record.trimmed_leading_ms,
                    record.created_at,
                ),
            )
        return record

    def list_edit_habits(
        self, *, modality: str | None = None, limit: int = 500
    ) -> list[EditHabitEventRecord]:
        with self._connect() as conn:
            if modality is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM edit_habit_events
                    WHERE modality = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (modality, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM edit_habit_events ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                EditHabitEventRecord(
                    id=r["id"],
                    approved_version_id=r["approved_version_id"],
                    raw_version_id=r["raw_version_id"],
                    modality=r["modality"],
                    sound_category=r["sound_category"],
                    duration_ratio=r["duration_ratio"],
                    applied_highpass_hz=r["applied_highpass_hz"],
                    applied_lowpass_hz=r["applied_lowpass_hz"],
                    applied_room_mix=r["applied_room_mix"],
                    trimmed_leading_ms=r["trimmed_leading_ms"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def list_review_events_enriched(self, *, limit: int = 500) -> list[dict[str, Any]]:
        """Return review events joined with version, asset, and latest QA metadata."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT re.id AS review_id, re.version_id, re.status, re.note,
                       re.tags_json, re.created_at,
                       v.asset_id, v.provider_id, v.model_id, v.sound_category,
                       v.duration_ms, v.edit_params_json, v.prompt,
                       a.role AS asset_role, a.slug AS asset_slug
                FROM review_events re
                INNER JOIN versions v ON v.id = re.version_id
                INNER JOIN assets a ON a.id = v.asset_id
                ORDER BY re.created_at DESC, re.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                qa_row = conn.execute(
                    """
                    SELECT crest_factor_db, lufs_i, band_energy_json, leading_silence_ms
                    FROM qa_reports
                    WHERE version_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (r["version_id"],),
                ).fetchone()
                out.append(
                    {
                        "review_id": r["review_id"],
                        "version_id": r["version_id"],
                        "status": r["status"],
                        "note": r["note"],
                        "tags": json.loads(r["tags_json"] or "[]"),
                        "created_at": r["created_at"],
                        "asset_id": r["asset_id"],
                        "asset_slug": r["asset_slug"],
                        "asset_role": r["asset_role"],
                        "provider_id": r["provider_id"],
                        "model_id": r["model_id"],
                        "sound_category": r["sound_category"] or "general",
                        "duration_ms": int(r["duration_ms"]),
                        "edit_params": json.loads(r["edit_params_json"] or "{}"),
                        "prompt": r["prompt"],
                        "qa_crest_factor_db": qa_row["crest_factor_db"] if qa_row else None,
                        "qa_lufs_i": qa_row["lufs_i"] if qa_row else None,
                        "qa_band_energy_db": (
                            json.loads(qa_row["band_energy_json"] or "{}") if qa_row else {}
                        ),
                    }
                )
            return out

    def enqueue_sync_event(
        self,
        event_type: str,
        payload: dict[str, Any],
    ) -> SyncOutboxRecord:
        record = SyncOutboxRecord(
            id=_new_id("out"),
            event_type=event_type,  # type: ignore[arg-type]
            payload=payload,
            created_at=utc_now_iso(),
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sync_outbox (
                    id, event_type, payload_json, created_at, synced_at, retry_count, last_error
                ) VALUES (?, ?, ?, ?, NULL, 0, NULL)
                """,
                (
                    record.id,
                    record.event_type,
                    json.dumps(record.payload, ensure_ascii=False, sort_keys=True),
                    record.created_at,
                ),
            )
        return record

    def list_pending_sync_events(self, limit: int = 50) -> list[SyncOutboxRecord]:
        return self.list_sync_events(include_synced=False, limit=limit)

    def list_sync_events(
        self,
        *,
        include_synced: bool = True,
        limit: int = 10000,
    ) -> list[SyncOutboxRecord]:
        where_sql = "" if include_synced else "WHERE synced_at IS NULL"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM sync_outbox
                {where_sql}
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                SyncOutboxRecord(
                    id=r["id"],
                    event_type=r["event_type"],
                    payload=json.loads(r["payload_json"] or "{}"),
                    created_at=r["created_at"],
                    synced_at=r["synced_at"],
                    retry_count=int(r["retry_count"]),
                    last_error=r["last_error"],
                )
                for r in rows
            ]

    def count_pending_sync_events(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM sync_outbox WHERE synced_at IS NULL"
            ).fetchone()
            return int(row["cnt"])

    def count_total_sync_events(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM sync_outbox").fetchone()
            return int(row["cnt"])

    def mark_sync_events_synced(self, event_ids: list[str]) -> int:
        if not event_ids:
            return 0
        now = utc_now_iso()
        placeholders = ",".join("?" for _ in event_ids)
        with self._connect() as conn:
            cur = conn.execute(
                f"""
                UPDATE sync_outbox
                SET synced_at = ?, last_error = NULL
                WHERE id IN ({placeholders})
                """,
                [now, *event_ids],
            )
            return int(cur.rowcount)

    def mark_sync_event_failed(self, event_id: str, error: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sync_outbox
                SET retry_count = retry_count + 1, last_error = ?
                WHERE id = ?
                """,
                (error[:500], event_id),
            )

    def clear_preference_learning_history(self) -> None:
        """Invalidate all preference pairs and clear edit habit events on explicit full reset."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE preference_pairs SET invalidated_at = ? WHERE invalidated_at IS NULL",
                (now,),
            )
            conn.execute("DELETE FROM edit_habit_events")
            conn.execute("DELETE FROM preference_models")

    # ---- Step 3: Audio Embeddings, Reference Anchors & Trained Preference Models ----

    def upsert_audio_embedding(
        self,
        *,
        version_id: str,
        model_key: str,
        dim: int,
        vector_blob: bytes,
        text_alignment: float | None = None,
    ) -> AudioEmbeddingRecord:
        now = utc_now_iso()
        rec_id = _new_id("emb")
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM audio_embeddings WHERE version_id = ? AND model_key = ?",
                (version_id, model_key),
            ).fetchone()
            if existing is not None:
                rec_id = str(existing["id"])
                conn.execute(
                    """
                    UPDATE audio_embeddings
                    SET dim = ?, vector_blob = ?, text_alignment = ?, created_at = ?
                    WHERE id = ?
                    """,
                    (dim, vector_blob, text_alignment, now, rec_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO audio_embeddings (
                        id, version_id, model_key, dim, vector_blob, text_alignment, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (rec_id, version_id, model_key, dim, vector_blob, text_alignment, now),
                )
        return AudioEmbeddingRecord(
            id=rec_id,
            version_id=version_id,
            model_key=model_key,
            dim=dim,
            text_alignment=text_alignment,
            created_at=now,
        )

    def get_audio_embedding(
        self, version_id: str, model_key: str
    ) -> tuple[AudioEmbeddingRecord, bytes] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM audio_embeddings WHERE version_id = ? AND model_key = ?",
                (version_id, model_key),
            ).fetchone()
            if row is None:
                return None
            rec = AudioEmbeddingRecord(
                id=row["id"],
                version_id=row["version_id"],
                model_key=row["model_key"],
                dim=int(row["dim"]),
                text_alignment=row["text_alignment"],
                created_at=row["created_at"],
            )
            return rec, bytes(row["vector_blob"])

    def get_best_audio_embedding(
        self, version_id: str
    ) -> tuple[AudioEmbeddingRecord, bytes] | None:
        """Prefer CLAP 512D embedding when available, falling back to 32D acoustic embedding."""
        clap = self.get_audio_embedding(version_id, "clap_htsat_512d")
        if clap is not None:
            return clap
        return self.get_audio_embedding(version_id, "acoustic_32d_v1")

    def add_reference_anchor(
        self,
        *,
        version_id: str,
        modality: str,
        sound_category: str = "general",
        note: str = "",
    ) -> ReferenceAnchorRecord:
        now = utc_now_iso()
        rec_id = _new_id("anc")
        with self._connect() as conn:
            ver_row = conn.execute("SELECT id FROM versions WHERE id = ?", (version_id,)).fetchone()
            if ver_row is None:
                raise KeyError(f"Version '{version_id}' not found.")
            existing = conn.execute(
                "SELECT id FROM reference_anchors WHERE version_id = ?", (version_id,)
            ).fetchone()
            if existing is not None:
                rec_id = str(existing["id"])
                conn.execute(
                    """
                    UPDATE reference_anchors
                    SET modality = ?, sound_category = ?, note = ?, created_at = ?
                    WHERE id = ?
                    """,
                    (modality, sound_category, note, now, rec_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO reference_anchors (
                        id, version_id, modality, sound_category, note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (rec_id, version_id, modality, sound_category, note, now),
                )
        return ReferenceAnchorRecord(
            id=rec_id,
            version_id=version_id,
            modality=modality,  # type: ignore[arg-type]
            sound_category=sound_category,
            note=note,
            created_at=now,
        )

    def remove_reference_anchor(self, version_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM reference_anchors WHERE version_id = ?", (version_id,))
            return int(cur.rowcount) > 0

    def list_reference_anchors(
        self,
        *,
        modality: str | None = None,
        sound_category: str | None = None,
    ) -> list[ReferenceAnchorRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if modality is not None:
            clauses.append("modality = ?")
            params.append(modality)
        if sound_category is not None:
            clauses.append("sound_category = ?")
            params.append(sound_category)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM reference_anchors {where_sql} ORDER BY created_at DESC",
                params,
            ).fetchall()
            return [
                ReferenceAnchorRecord(
                    id=r["id"],
                    version_id=r["version_id"],
                    modality=r["modality"],
                    sound_category=r["sound_category"],
                    note=r["note"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def upsert_preference_model(
        self,
        *,
        scope_key: str,
        embedding_model: str,
        dim: int,
        weights_blob: bytes,
        pair_count: int,
        cv_accuracy: float | None = None,
    ) -> PreferenceModelRecord:
        now = utc_now_iso()
        rec_id = _new_id("mdl")
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM preference_models WHERE scope_key = ?", (scope_key,)
            ).fetchone()
            if existing is not None:
                rec_id = str(existing["id"])
                conn.execute(
                    """
                    UPDATE preference_models
                    SET embedding_model = ?, dim = ?, weights_blob = ?,
                        pair_count = ?, cv_accuracy = ?, trained_at = ?
                    WHERE id = ?
                    """,
                    (embedding_model, dim, weights_blob, pair_count, cv_accuracy, now, rec_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO preference_models (
                        id, scope_key, embedding_model, dim, weights_blob,
                        pair_count, cv_accuracy, trained_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec_id,
                        scope_key,
                        embedding_model,
                        dim,
                        weights_blob,
                        pair_count,
                        cv_accuracy,
                        now,
                    ),
                )
        return PreferenceModelRecord(
            id=rec_id,
            scope_key=scope_key,
            embedding_model=embedding_model,
            dim=dim,
            pair_count=pair_count,
            cv_accuracy=cv_accuracy,
            trained_at=now,
        )

    def get_preference_model(self, scope_key: str) -> tuple[PreferenceModelRecord, bytes] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM preference_models WHERE scope_key = ?", (scope_key,)
            ).fetchone()
            if row is None:
                return None
            rec = PreferenceModelRecord(
                id=row["id"],
                scope_key=row["scope_key"],
                embedding_model=row["embedding_model"],
                dim=int(row["dim"]),
                pair_count=int(row["pair_count"]),
                cv_accuracy=row["cv_accuracy"],
                trained_at=row["trained_at"],
            )
            return rec, bytes(row["weights_blob"])

    def list_preference_models(self) -> list[PreferenceModelRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM preference_models ORDER BY trained_at DESC"
            ).fetchall()
            return [
                PreferenceModelRecord(
                    id=r["id"],
                    scope_key=r["scope_key"],
                    embedding_model=r["embedding_model"],
                    dim=int(r["dim"]),
                    pair_count=int(r["pair_count"]),
                    cv_accuracy=r["cv_accuracy"],
                    trained_at=r["trained_at"],
                )
                for r in rows
            ]

    # ---- Tree Queries & Read-only Manifest Snapshot ----

    def build_tree_snapshot(
        self,
        *,
        set_slug: str | None = None,
        asset_slug: str | None = None,
    ) -> dict[str, Any]:
        """Build a structured tree of sets -> assets -> versions (with QA & latest exports)."""
        with self._connect() as conn:
            if set_slug:
                set_rows = conn.execute(
                    "SELECT * FROM sets WHERE slug = ? ORDER BY created_at ASC", (set_slug,)
                ).fetchall()
            else:
                set_rows = conn.execute("SELECT * FROM sets ORDER BY created_at ASC").fetchall()

            sets_out: list[dict[str, Any]] = []
            for srow in set_rows:
                if asset_slug:
                    asset_rows = conn.execute(
                        "SELECT * FROM assets WHERE set_id = ? AND slug = ? ORDER BY slug ASC",
                        (srow["id"], asset_slug),
                    ).fetchall()
                else:
                    asset_rows = conn.execute(
                        "SELECT * FROM assets WHERE set_id = ? ORDER BY slug ASC",
                        (srow["id"],),
                    ).fetchall()

                if asset_slug and not asset_rows:
                    continue

                assets_out: list[dict[str, Any]] = []
                for arow in asset_rows:
                    ver_rows = conn.execute(
                        "SELECT * FROM versions WHERE asset_id = ? ORDER BY seq_num ASC",
                        (arow["id"],),
                    ).fetchall()
                    versions_out: list[dict[str, Any]] = []
                    for vrow in ver_rows:
                        ver = self._row_to_version(vrow)
                        qa_row = conn.execute(
                            """
                            SELECT * FROM qa_reports
                            WHERE version_id = ?
                            ORDER BY created_at DESC, rowid DESC
                            LIMIT 1
                            """,
                            (ver.id,),
                        ).fetchone()
                        qa = self._row_to_qa(qa_row) if qa_row is not None else None
                        exp_rows = conn.execute(
                            """
                            SELECT * FROM exports
                            WHERE version_id = ?
                            ORDER BY exported_at DESC
                            """,
                            (ver.id,),
                        ).fetchall()
                        versions_out.append(
                            {
                                **ver.model_dump(mode="json"),
                                "qa": qa.model_dump(mode="json") if qa else None,
                                "exports": [dict(er) for er in exp_rows],
                            }
                        )
                    assets_out.append(
                        {
                            **dict(arow),
                            "versions": versions_out,
                        }
                    )
                sets_out.append(
                    {
                        **dict(srow),
                        "assets": assets_out,
                    }
                )

        return {
            "schema_version": SCHEMA_VERSION,
            "generated_at": utc_now_iso(),
            "read_only_snapshot": True,
            "sets": sets_out,
        }

    def write_manifest_snapshot(self, manifest_path: Path) -> dict[str, Any]:
        """Atomically write the read-only `manifest.json` snapshot from SQLite."""
        snapshot = self.build_tree_snapshot()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = manifest_path.with_name(f".manifest_tmp_{uuid.uuid4().hex[:8]}.json")
        tmp_path.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, manifest_path)
        return snapshot
