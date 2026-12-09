"""Safe atomic asset export with path containment, conflict checks, and Unity .meta preservation."""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

from soundforge.core.models import ExportRecord, utc_now_iso
from soundforge.core.presets import AudioPreset, get_preset
from soundforge.core.project import ProjectPaths
from soundforge.core.qa import inspect_audio_file, sha256_file
from soundforge.core.storage import StateStore


class ExportError(RuntimeError):
    """Base error for export safety blocks."""


class ExportNotApprovedError(ExportError):
    """Raised when attempting to export an unreviewed or rejected version."""


class ExportBlockedError(ExportError):
    """Raised when attempting to export a QA-blocked or corrupted audio version."""


class ExportPathError(ExportError):
    """Raised when target export path escapes the project's designated output directory."""


class ExportConflictError(ExportError):
    """Raised when target file exists unexpectedly or was modified outside SoundForge."""


def resolve_safe_export_path(
    project_root: Path,
    output_dir: str,
    target_rel_path: str,
) -> tuple[Path, str]:
    """Resolve and strictly confine target_rel_path inside `<project_root>/<output_dir>`."""
    cleaned = target_rel_path.replace("\\", "/").lstrip("/")
    if not cleaned:
        raise ExportPathError("Target export path cannot be empty.")

    output_root = (project_root / output_dir).resolve()
    candidate = (output_root / cleaned).resolve()
    try:
        rel_inside = candidate.relative_to(output_root)
    except ValueError as exc:
        raise ExportPathError(
            f"Export path '{target_rel_path}' escapes designated output directory '{output_root}'."
        ) from exc

    return candidate, rel_inside.as_posix()


def export_approved_version(
    *,
    paths: ProjectPaths,
    store: StateStore,
    output_dir: str,
    version_id: str,
    target_rel_path: str | None = None,
    preset_id: str | None = None,
    force: bool = False,
) -> ExportRecord:
    """Atomically export an explicitly approved version into the game project output folder.

    Safety invariants:
    1. Only versions with `review_status == 'approved'` can be exported.
    2. Versions with `qa.verdict == 'blocked'` or failed decode are unconditionally blocked.
    3. Export path is strictly confined to `<project_root>/<output_dir>`.
    4. Existing untracked or externally modified target files block export unless `force=True`.
    5. Unity `.meta` sibling files are NEVER modified or deleted.
    6. Writes to a sibling temp file, re-decodes to verify integrity, then executes `os.replace`.
    """
    version = store.get_version(version_id)
    asset = store.get_asset(version.asset_id)

    if version.review_status != "approved":
        raise ExportNotApprovedError(
            f"Version '{version.id}' has review_status='{version.review_status}'. "
            "Explicitly approve the version before exporting."
        )

    qa = store.get_latest_qa_report(version.id)
    if qa is None or qa.verdict == "blocked" or not qa.decode_verified:
        raise ExportBlockedError(f"Version '{version.id}' is blocked by QA and cannot be exported.")

    effective_rel_path = target_rel_path or asset.default_rel_path
    target_path, normalized_rel_path = resolve_safe_export_path(
        paths.root, output_dir, effective_rel_path
    )

    effective_preset_id = preset_id or version.preset_id or "unity_3d_sfx"
    preset: AudioPreset = get_preset(effective_preset_id)

    source_file = (paths.agent_dir / version.rel_path).resolve()
    if not source_file.is_file():
        raise ExportBlockedError(
            f"Workspace file missing for version '{version.id}': {source_file}"
        )

    # Conflict check before touching target_path
    if target_path.exists():
        existing_sha = sha256_file(target_path)
        last_export = store.get_latest_export_for_path(normalized_rel_path)
        if last_export is None and not force:
            raise ExportConflictError(
                f"Untracked file already exists at '{normalized_rel_path}'. "
                "Choose a new path or pass --force to overwrite explicitly."
            )
        if last_export is not None and existing_sha != last_export.target_sha256 and not force:
            raise ExportConflictError(
                f"Target file '{normalized_rel_path}' was modified externally "
                f"(expected sha256={last_export.target_sha256[:12]}, got {existing_sha[:12]}). "
                "Choose a new path or pass --force to replace explicitly."
            )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(
        f".soundforge_export_{uuid.uuid4().hex[:8]}{target_path.suffix}"
    )

    try:
        # Copy exact approved audio bytes without silently altering what the developer approved
        shutil.copy2(source_file, tmp_path)

        # Re-decode verify temp file before atomic swap
        probe, verify_qa = inspect_audio_file(
            tmp_path,
            version_id=version.id,
            role=asset.role,
            preset=preset,
            inherited_clipping_warning=qa.clipping_suspected or qa.inherited_clipping_warning,
        )
        if probe is None or verify_qa.verdict == "blocked" or not verify_qa.decode_verified:
            raise ExportBlockedError(
                f"Exported temporary file failed re-decode verification: {verify_qa.warnings}"
            )

        exported_sha = sha256_file(tmp_path)

        # Check Unity .meta sibling BEFORE and NEVER touch it
        meta_path = Path(f"{target_path}.meta")
        meta_preserved = bool(preset.preserve_unity_meta and meta_path.is_file())

        # Atomic replacement on the same filesystem (preserves sibling .meta untouched)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    record = ExportRecord(
        id=f"exp_{uuid.uuid4().hex[:12]}",
        version_id=version.id,
        asset_id=asset.id,
        target_rel_path=normalized_rel_path,
        target_sha256=exported_sha,
        meta_preserved=meta_preserved,
        preset_id=preset.preset_id,
        exported_at=utc_now_iso(),
    )
    store.insert_export(record)
    store.write_manifest_snapshot(paths.manifest)
    return record
