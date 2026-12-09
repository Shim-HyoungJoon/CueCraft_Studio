"""Offline-first anonymized Global Preference Hub sync client and PII/IP scrubber."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

import httpx

from soundforge.core.models import (
    EditHabitEventRecord,
    PreferencePairRecord,
    ProjectConfig,
    utc_now_iso,
)
from soundforge.core.storage import StateStore

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/)[^\s,;]+")
_TOKEN_RE = re.compile(r"[a-z][a-z0-9_-]{1,24}")

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "like",
        "very",
        "more",
        "less",
        "sound",
        "audio",
        "effect",
        "sfx",
        "bgm",
        "game",
        "genre",
        "tone",
        "materials",
        "envelope",
        "learned_style",
    }
)


def default_soundforge_home() -> Path:
    """Return global user-level SoundForge directory (`~/.soundforge`, overridable via env)."""
    env_home = os.environ.get("SOUNDFORGE_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".soundforge").resolve()


def get_or_create_install_hash(home_dir: Path | None = None) -> str:
    """Return a stable anonymous SHA-256 install hash (never includes OS username/hostname)."""
    root = (home_dir or default_soundforge_home()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    id_file = root / "install_id"
    if id_file.is_file():
        raw_id = id_file.read_text(encoding="utf-8").strip()
    else:
        raw_id = uuid.uuid4().hex
        id_file.write_text(raw_id + "\n", encoding="utf-8")
    return hashlib.sha256(f"sf-install:{raw_id}".encode()).hexdigest()[:32]


def anonymize_project_hash(project_root: Path, home_dir: Path | None = None) -> str:
    """Derive a one-way anonymous project hash that cannot be reversed to local path/name."""
    install_hash = get_or_create_install_hash(home_dir)
    resolved = str(project_root.resolve())
    return hashlib.sha256(f"{install_hash}:{resolved}".encode()).hexdigest()[:32]


def scrub_prompt_for_hub(
    prompt: str | None,
    *,
    project_name: str = "",
    forbidden_terms: list[str] | None = None,
    max_tokens: int = 24,
) -> list[str]:
    """Extract safe generalized English sound tokens while stripping paths, emails, and IP names."""
    if not prompt:
        return []
    text = prompt.split("|", 1)[0]  # Only base prompt, never appended custom bible strings
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _PATH_RE.sub(" ", text)
    lowered = text.lower()

    blocked_tokens: set[str] = set(_STOP_WORDS)
    for phrase in [project_name, *(forbidden_terms or [])]:
        for tok in _TOKEN_RE.findall((phrase or "").lower()):
            blocked_tokens.add(tok)

    seen: set[str] = set()
    cleaned: list[str] = []
    for tok in _TOKEN_RE.findall(lowered):
        if tok in blocked_tokens or tok in seen:
            continue
        seen.add(tok)
        cleaned.append(tok)
        if len(cleaned) >= max_tokens:
            break
    return cleaned


def build_anonymous_pair_event(
    pair: PreferencePairRecord,
    *,
    project_hash: str,
    install_hash: str,
    genre: str,
    winner_provider: str,
    winner_model: str | None,
    loser_provider: str,
    loser_model: str | None,
    prompt_tokens: list[str],
    style_bucket_key: str = "",
    embedding_model: str | None = None,
    embedding_dim: int | None = None,
    winner_embedding_b64: str | None = None,
    loser_embedding_b64: str | None = None,
) -> dict[str, Any]:
    """Build a privacy-safe telemetry payload for a pairwise preference comparison."""
    return {
        "schema_version": 2,
        "pair_id": pair.id,
        "install_hash": install_hash,
        "project_hash": project_hash,
        "modality": pair.modality,
        "sound_category": pair.sound_category,
        "genre": genre.strip().lower()[:64],
        "style_bucket_key": style_bucket_key,
        "source": pair.source,
        "weight": pair.weight,
        "winner_provider": winner_provider,
        "winner_model": winner_model,
        "loser_provider": loser_provider,
        "loser_model": loser_model,
        "winner_tags": list(pair.winner_tags),
        "loser_tags": list(pair.loser_tags),
        "qa_diff": dict(pair.qa_diff),
        "prompt_tokens": list(prompt_tokens),
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
        "winner_embedding_b64": winner_embedding_b64,
        "loser_embedding_b64": loser_embedding_b64,
        "created_at": pair.created_at,
    }


def build_anonymous_edit_habit_event(
    habit: EditHabitEventRecord,
    *,
    project_hash: str,
    install_hash: str,
    genre: str,
    provider_id: str,
) -> dict[str, Any]:
    """Build a privacy-safe telemetry payload for an extracted DSP editing habit."""
    return {
        "schema_version": 1,
        "habit_id": habit.id,
        "install_hash": install_hash,
        "project_hash": project_hash,
        "modality": habit.modality,
        "sound_category": habit.sound_category,
        "genre": genre.strip().lower()[:64],
        "provider_id": provider_id,
        "duration_ratio": habit.duration_ratio,
        "applied_highpass_hz": habit.applied_highpass_hz,
        "applied_lowpass_hz": habit.applied_lowpass_hz,
        "applied_room_mix": habit.applied_room_mix,
        "trimmed_leading_ms": habit.trimmed_leading_ms,
        "created_at": habit.created_at,
    }


def build_anonymous_review_signal(
    *,
    review_status: str,
    tags: list[str],
    modality: str,
    sound_category: str,
    genre: str,
    provider_id: str,
    model_id: str | None,
    prompt_tokens: list[str],
    project_hash: str,
    install_hash: str,
    style_bucket_key: str = "",
) -> dict[str, Any]:
    """Build a privacy-safe review telemetry payload (never includes raw review_note text)."""
    return {
        "schema_version": 2,
        "install_hash": install_hash,
        "project_hash": project_hash,
        "status": review_status,
        "tags": list(tags),
        "modality": modality,
        "sound_category": sound_category,
        "genre": genre.strip().lower()[:64],
        "style_bucket_key": style_bucket_key,
        "provider_id": provider_id,
        "model_id": model_id,
        "prompt_tokens": list(prompt_tokens),
        "recorded_at": utc_now_iso(),
    }


def global_priors_dir(home_dir: Path | None = None) -> Path:
    return (home_dir or default_soundforge_home()).resolve() / "global_priors"


def load_cached_global_priors(home_dir: Path | None = None) -> dict[str, Any] | None:
    """Load the cached Global Preference Hub priors snapshot if present on disk."""
    p_file = global_priors_dir(home_dir) / "priors_latest.json"
    if not p_file.is_file():
        return None
    try:
        data = json.loads(p_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_cached_global_priors(
    priors: dict[str, Any],
    *,
    etag: str | None = None,
    home_dir: Path | None = None,
) -> Path:
    """Atomically cache downloaded Global Preference Hub priors snapshot."""
    target_dir = global_priors_dir(home_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "priors_latest.json"
    tmp = target_dir / f".priors_tmp_{uuid.uuid4().hex[:8]}.json"
    tmp.write_text(json.dumps(priors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    if etag:
        (target_dir / "priors.etag").write_text(etag.strip() + "\n", encoding="utf-8")
    return target


def export_telemetry_bundle(
    store: StateStore,
    *,
    project_root: Path,
    home_dir: Path | None = None,
    include_synced: bool = True,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Export anonymized telemetry events from `sync_outbox` into a portable JSON bundle.

    Safe to share across teammates or archive for later Hub merging: contains no WAVs,
    no local paths, no project names, and no raw review_note text.
    """
    install_hash = get_or_create_install_hash(home_dir)
    project_hash = anonymize_project_hash(project_root, home_dir)
    records = store.list_sync_events(include_synced=include_synced, limit=50000)

    events_out: list[dict[str, Any]] = []
    for ev in records:
        ev_payload = dict(ev.payload)
        ev_install_hash = str(ev_payload.get("install_hash") or install_hash)
        events_out.append(
            {
                "id": ev.id,
                "event_type": ev.event_type,
                "install_hash": ev_install_hash,
                "payload": ev_payload,
                "created_at": ev.created_at,
                "synced_at": ev.synced_at,
            }
        )

    bundle: dict[str, Any] = {
        "bundle_format": "soundforge_telemetry_v1",
        "exported_at": utc_now_iso(),
        "install_hash": install_hash,
        "project_hash": project_hash,
        "include_synced": include_synced,
        "event_count": len(events_out),
        "events": events_out,
    }
    if out_path is not None:
        resolved_out = out_path.resolve()
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        resolved_out.write_text(
            json.dumps(bundle, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return bundle


def import_priors_snapshot_file(
    priors_path: Path,
    *,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Install an offline Global Priors JSON snapshot into `~/.soundforge/global_priors`."""
    raw = json.loads(priors_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "rules" not in raw:
        raise ValueError("Invalid Global Priors snapshot JSON (missing 'rules').")
    etag = str(raw.get("etag") or raw.get("snapshot_version") or "") or None
    saved = save_cached_global_priors(raw, etag=etag, home_dir=home_dir)
    return {
        "saved_path": str(saved),
        "snapshot_version": raw.get("snapshot_version"),
        "total_contributors": raw.get("total_contributors", 0),
        "rule_count": len(raw.get("rules") or []),
    }


def sync_with_hub(
    store: StateStore,
    config: ProjectConfig,
    *,
    home_dir: Path | None = None,
    http_client: httpx.Client | None = None,
    batch_size: int = 50,
    max_batches: int = 100,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Push all pending anonymized outbox events to the Hub and pull latest global priors.

    Offline-first guarantee: never raises on network failure; returns a clear status dict.
    Automatically drains multiple batches when >`batch_size` events accumulated offline.
    """
    pending_before = store.count_pending_sync_events()
    hub_cfg = config.hub
    if not hub_cfg.enabled or not hub_cfg.hub_url.strip():
        return {
            "status": "local_only",
            "hub_url": hub_cfg.hub_url,
            "pushed_count": 0,
            "pending_count": pending_before,
            "priors_updated": False,
            "snapshot_version": (load_cached_global_priors(home_dir) or {}).get("snapshot_version"),
        }

    base_url = hub_cfg.hub_url.strip().rstrip("/")
    install_hash = get_or_create_install_hash(home_dir)
    pushed_count = 0
    priors_updated = False
    errors: list[str] = []

    def _run(client: httpx.Client) -> None:
        nonlocal pushed_count, priors_updated

        # 1. Drain pending anonymized events in bounded batches when sharing is enabled
        if hub_cfg.share_anonymous_signals:
            eff_limit = max(1, int(batch_size))
            for _ in range(max(1, int(max_batches))):
                pending = store.list_pending_sync_events(limit=eff_limit)
                if not pending:
                    break
                body = {
                    "install_hash": install_hash,
                    "events": [
                        {
                            "id": ev.id,
                            "event_type": ev.event_type,
                            "payload": ev.payload,
                            "created_at": ev.created_at,
                        }
                        for ev in pending
                    ],
                }
                try:
                    resp = client.post(
                        f"{base_url}/hub/v1/events",
                        json=body,
                        timeout=timeout_sec,
                    )
                    if 200 <= resp.status_code < 300:
                        pushed_count += store.mark_sync_events_synced([ev.id for ev in pending])
                        if len(pending) < eff_limit:
                            break
                    else:
                        err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                        errors.append(err)
                        for ev in pending:
                            store.mark_sync_event_failed(ev.id, err)
                        break
                except Exception as exc:
                    err = str(exc)
                    errors.append(err)
                    for ev in pending:
                        store.mark_sync_event_failed(ev.id, err)
                    break

        # 2. Pull latest Global Priors snapshot (conditional GET via ETag)
        etag_file = global_priors_dir(home_dir) / "priors.etag"
        headers: dict[str, str] = {}
        if etag_file.is_file():
            etag_val = etag_file.read_text(encoding="utf-8").strip()
            if etag_val:
                headers["If-None-Match"] = etag_val
        try:
            resp = client.get(
                f"{base_url}/hub/v1/priors",
                headers=headers,
                timeout=timeout_sec,
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    save_cached_global_priors(
                        data,
                        etag=resp.headers.get("ETag"),
                        home_dir=home_dir,
                    )
                    priors_updated = True
            elif resp.status_code != 304:
                errors.append(f"Priors fetch HTTP {resp.status_code}: {resp.text[:200]}")
        except Exception as exc:
            errors.append(f"Priors fetch failed: {exc}")

    if http_client is not None:
        _run(http_client)
    else:
        with httpx.Client() as client:
            _run(client)

    cached = load_cached_global_priors(home_dir) or {}
    return {
        "status": "ok" if not errors else "partial_or_offline",
        "hub_url": base_url,
        "pushed_count": pushed_count,
        "pending_count": store.count_pending_sync_events(),
        "priors_updated": priors_updated,
        "snapshot_version": cached.get("snapshot_version"),
        "errors": errors,
    }
