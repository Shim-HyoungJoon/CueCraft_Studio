"""Offline telemetry merger and remote Hub batch uploader.

Allows collecting anonymized preference telemetry from multiple teammates' machines
(exported JSON bundles, raw `.sound-agent/state.sqlite` files, or existing `hub.sqlite`
databases), merging them idempotently into a single `hub.sqlite` ledger, building an
offline Global Priors snapshot, and/or pushing everything to a remote Hub server later.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from soundforge.hub.aggregator import build_global_priors_snapshot
from soundforge.hub.storage import HubStore

VALID_EVENT_TYPES: frozenset[str] = frozenset(
    {"preference_pair", "edit_habit", "pair_invalidation", "review_signal"}
)
_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {".venv", "venv", ".git", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache"}
)
_SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".json", ".sqlite", ".db"})


def discover_telemetry_sources(
    sources: list[Path],
    *,
    exclude_path: Path | None = None,
) -> list[Path]:
    """Expand files and directories into a deduplicated, sorted list of candidate source files."""
    excluded = exclude_path.resolve() if exclude_path is not None else None
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if excluded is not None and rp == excluded:
            return
        if rp not in seen and rp.is_file():
            seen.add(rp)
            found.append(rp)

    for src in sources:
        p = src.expanduser()
        if p.is_file():
            _add(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if not child.is_file():
                    continue
                if any(part in _SKIP_DIR_NAMES for part in child.parts):
                    continue
                if child.suffix.lower() in _SUPPORTED_SUFFIXES:
                    _add(child)
        else:
            raise FileNotFoundError(f"Telemetry source not found: {src}")

    return found


def _fallback_install_hash_for_file(path: Path) -> str:
    return hashlib.sha256(f"sf-file-src:{path.resolve()}".encode()).hexdigest()[:32]


def _extract_events_from_json(
    path: Path,
) -> tuple[str, list[tuple[str, dict[str, Any]]], str | None]:
    """Read anonymized events from a `soundforge_telemetry_v1` JSON file."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return "skipped", [], f"invalid JSON: {exc}"

    if not isinstance(raw, dict) or not isinstance(raw.get("events"), list):
        return "skipped", [], "not a telemetry bundle (missing 'events' list)"

    default_install = str(raw.get("install_hash") or "").strip() or _fallback_install_hash_for_file(
        path
    )
    extracted: list[tuple[str, dict[str, Any]]] = []
    for item in raw["events"]:
        if not isinstance(item, dict):
            continue
        ev_type = str(item.get("event_type") or "")
        payload = item.get("payload")
        if ev_type not in VALID_EVENT_TYPES or not isinstance(payload, dict):
            continue
        ev_install = (
            str(item.get("install_hash") or payload.get("install_hash") or "").strip()
            or default_install
        )
        ev_dict = {
            "id": str(item.get("id") or ""),
            "event_type": ev_type,
            "payload": payload,
            "created_at": str(item.get("created_at") or ""),
        }
        extracted.append((ev_install, ev_dict))

    return "telemetry_json", extracted, None


def _extract_events_from_sqlite(
    path: Path,
) -> tuple[str, list[tuple[str, dict[str, Any]]], str | None]:
    """Read anonymized events from either a project `.sound-agent/state.sqlite` or `hub.sqlite`."""
    try:
        conn = sqlite3.connect(str(path), timeout=5.0)
        conn.row_factory = sqlite3.Row
    except Exception as exc:
        return "skipped", [], f"cannot open SQLite file: {exc}"

    try:
        tables = {
            str(r["name"])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        fallback_install = _fallback_install_hash_for_file(path)
        extracted: list[tuple[str, dict[str, Any]]] = []

        if "hub_events" in tables:
            rows = conn.execute(
                """
                SELECT id, client_event_id, install_hash, event_type, payload_json, received_at
                FROM hub_events
                ORDER BY received_at ASC
                """
            ).fetchall()
            for r in rows:
                ev_type = str(r["event_type"] or "")
                if ev_type not in VALID_EVENT_TYPES:
                    continue
                try:
                    payload = json.loads(r["payload_json"] or "{}")
                except Exception:
                    continue
                if not isinstance(payload, dict):
                    continue
                ev_install = str(r["install_hash"] or "").strip() or fallback_install
                ev_id = str(r["client_event_id"] or r["id"] or "")
                extracted.append(
                    (
                        ev_install,
                        {
                            "id": ev_id,
                            "event_type": ev_type,
                            "payload": payload,
                            "created_at": str(r["received_at"] or ""),
                        },
                    )
                )
            return "hub_sqlite", extracted, None

        if "sync_outbox" in tables:
            rows = conn.execute(
                """
                SELECT id, event_type, payload_json, created_at
                FROM sync_outbox
                ORDER BY created_at ASC
                """
            ).fetchall()
            for r in rows:
                ev_type = str(r["event_type"] or "")
                if ev_type not in VALID_EVENT_TYPES:
                    continue
                try:
                    payload = json.loads(r["payload_json"] or "{}")
                except Exception:
                    continue
                if not isinstance(payload, dict):
                    continue
                ev_install = str(payload.get("install_hash") or "").strip() or fallback_install
                extracted.append(
                    (
                        ev_install,
                        {
                            "id": str(r["id"] or ""),
                            "event_type": ev_type,
                            "payload": payload,
                            "created_at": str(r["created_at"] or ""),
                        },
                    )
                )
            return "project_sqlite", extracted, None

        return "skipped", [], "SQLite file has neither 'sync_outbox' nor 'hub_events'"
    except Exception as exc:
        return "skipped", [], f"SQLite read error: {exc}"
    finally:
        conn.close()


def collect_events_from_sources(
    sources: list[Path],
    *,
    exclude_path: Path | None = None,
) -> dict[str, Any]:
    """Parse all discovered source files and group anonymized events by `install_hash`."""
    files = discover_telemetry_sources(sources, exclude_path=exclude_path)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    processed_files: list[dict[str, Any]] = []
    skipped_files: list[dict[str, Any]] = []
    total_extracted = 0

    for fpath in files:
        if fpath.suffix.lower() == ".json":
            kind, items, err = _extract_events_from_json(fpath)
        else:
            kind, items, err = _extract_events_from_sqlite(fpath)

        if kind == "skipped":
            skipped_files.append({"path": str(fpath), "reason": err or "unsupported"})
            continue

        for install_hash, ev in items:
            grouped[install_hash].append(ev)
        total_extracted += len(items)
        processed_files.append({"path": str(fpath), "kind": kind, "events": len(items)})

    return {
        "grouped_events": dict(grouped),
        "processed_files": processed_files,
        "skipped_files": skipped_files,
        "total_extracted": total_extracted,
    }


def merge_telemetry_into_hub(
    sources: list[Path],
    *,
    target_db: Path,
    min_unique_contributors: int = 2,
    per_user_cap: int = 20,
    rebuild_snapshot: bool = True,
    export_priors_path: Path | None = None,
) -> dict[str, Any]:
    """Merge mixed telemetry bundles / project SQLite DBs / Hub DBs into a single `hub.sqlite`."""
    resolved_db = target_db.expanduser().resolve()
    collected = collect_events_from_sources(sources, exclude_path=resolved_db)

    store = HubStore(resolved_db)
    store.initialize()

    accepted = 0
    duplicates = 0
    invalidations = 0
    for install_hash, ev_list in collected["grouped_events"].items():
        if not ev_list:
            continue
        res = store.ingest_events(install_hash=install_hash, events=ev_list)
        accepted += res["accepted"]
        duplicates += res["duplicates"]
        invalidations += res["invalidations"]

    snapshot_info: dict[str, Any] | None = None
    if rebuild_snapshot:
        version, etag, payload = build_global_priors_snapshot(
            store,
            min_unique_contributors=min_unique_contributors,
            per_user_cap=per_user_cap,
        )
        snapshot_info = {
            "snapshot_version": version,
            "etag": etag,
            "total_contributors": payload.get("total_contributors", 0),
            "total_events": payload.get("total_events", 0),
            "rules_count": len(payload.get("rules") or []),
            "style_buckets_count": len(payload.get("style_buckets") or {}),
        }
        if export_priors_path is not None:
            out_p = export_priors_path.expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            snapshot_info["exported_priors_path"] = str(out_p)

    stats = store.get_stats()
    return {
        "mode": "local_hub_db",
        "target_db": str(resolved_db),
        "processed_files": collected["processed_files"],
        "skipped_files": collected["skipped_files"],
        "extracted_events": collected["total_extracted"],
        "accepted": accepted,
        "duplicates": duplicates,
        "invalidations": invalidations,
        "db_total_events": stats["total_events"],
        "db_total_contributors": stats["total_contributors"],
        "snapshot": snapshot_info,
    }


def push_telemetry_to_hub(
    sources: list[Path],
    *,
    hub_url: str,
    batch_size: int = 100,
    timeout_sec: float = 15.0,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Upload events from telemetry bundles, project DBs, or a merged `hub.sqlite` to a Hub."""
    base_url = hub_url.strip().rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("hub_url must start with http:// or https://")

    collected = collect_events_from_sources(sources)
    accepted = 0
    duplicates = 0
    invalidations = 0
    batches_sent = 0
    errors: list[str] = []

    def _run(client: httpx.Client) -> None:
        nonlocal accepted, duplicates, invalidations, batches_sent
        eff_batch = max(1, int(batch_size))
        for install_hash, ev_list in collected["grouped_events"].items():
            for idx in range(0, len(ev_list), eff_batch):
                chunk = ev_list[idx : idx + eff_batch]
                body = {"install_hash": install_hash, "events": chunk}
                try:
                    resp = client.post(
                        f"{base_url}/hub/v1/events",
                        json=body,
                        timeout=timeout_sec,
                    )
                    if 200 <= resp.status_code < 300:
                        data = resp.json()
                        accepted += int(data.get("accepted", 0))
                        duplicates += int(data.get("duplicates", 0))
                        invalidations += int(data.get("invalidations", 0))
                        batches_sent += 1
                    else:
                        errors.append(
                            f"HTTP {resp.status_code} ({install_hash[:8]}): {resp.text[:200]}"
                        )
                except Exception as exc:
                    errors.append(f"Request failed ({install_hash[:8]}): {exc}")

    if http_client is not None:
        _run(http_client)
    else:
        with httpx.Client() as client:
            _run(client)

    return {
        "mode": "remote_hub_push",
        "hub_url": base_url,
        "processed_files": collected["processed_files"],
        "skipped_files": collected["skipped_files"],
        "extracted_events": collected["total_extracted"],
        "contributors_in_sources": len(collected["grouped_events"]),
        "batches_sent": batches_sent,
        "accepted": accepted,
        "duplicates": duplicates,
        "invalidations": invalidations,
        "status": "ok" if not errors else "partial_error",
        "errors": errors,
    }
