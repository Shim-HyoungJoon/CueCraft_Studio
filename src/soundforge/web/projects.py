"""Per-user multi-game-project workspace registry for CueCraft Studio.

Layout inside a user's workspace root (`user_root`):
  - `.sound-agent/projects.json`             : registry of projects + active_project_id
  - Default project (`id == "default"`)      : lives directly at `user_root` (100% backward compat)
  - Additional game projects (`id == slug`)  : live at `user_root/.sound-agent/projects/<slug>/`

Each game project has its own isolated SQLite ledger, workspace audio files,
Audio Bible, Game Profile, GDD documents, preference rules, and reference anchors.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from soundforge.core.models import utc_now_iso
from soundforge.core.service import SoundForgeService

_PROJECT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_REGISTRY_FILENAME = "projects.json"
_PROJECTS_SUBDIR = "projects"


def _slugify_project_id(name: str, existing_ids: set[str]) -> str:
    tokens = re.findall(r"[a-z0-9]+", name.lower())
    base = "_".join(tokens)[:32].strip("_-")
    if not base or base == "default" or not _PROJECT_ID_RE.match(base):
        base = f"proj_{uuid.uuid4().hex[:6]}"
    candidate = base
    idx = 2
    while candidate in existing_ids or candidate == "default":
        suffix = f"_{idx}"
        candidate = f"{base[: 48 - len(suffix)]}{suffix}"
        idx += 1
    return candidate


def _validate_project_name(raw: str) -> str:
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        raise ValueError("프로젝트 이름을 입력해주세요.")
    if len(cleaned) > 60:
        raise ValueError("프로젝트 이름은 60자 이내로 입력해주세요.")
    return cleaned


class ProjectRegistry:
    """Thread-safe manager for multiple isolated game projects inside a workspace root."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @staticmethod
    def _registry_path(user_root: Path) -> Path:
        return user_root / ".sound-agent" / _REGISTRY_FILENAME

    @staticmethod
    def _projects_base(user_root: Path) -> Path:
        return user_root / ".sound-agent" / _PROJECTS_SUBDIR

    def _dir_for_id(self, user_root: Path, project_id: str) -> Path:
        if project_id == "default":
            return user_root.resolve()
        if not _PROJECT_ID_RE.match(project_id):
            raise ValueError(f"Invalid project id: {project_id}")
        base = self._projects_base(user_root).resolve()
        target = (base / project_id).resolve()
        try:
            target.relative_to(base)
        except ValueError as exc:
            raise ValueError(f"Invalid project path: {project_id}") from exc
        return target

    @staticmethod
    def _has_db(project_dir: Path) -> bool:
        return (project_dir / ".sound-agent" / "state.sqlite").is_file()

    def _save_unlocked(self, user_root: Path, data: dict[str, Any]) -> None:
        reg_path = self._registry_path(user_root)
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = reg_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(reg_path)

    def _load_or_init_unlocked(self, user_root: Path) -> dict[str, Any]:
        reg_path = self._registry_path(user_root)
        data: dict[str, Any] | None = None
        if reg_path.is_file():
            try:
                parsed = json.loads(reg_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and isinstance(parsed.get("projects"), list):
                    data = parsed
            except Exception:
                data = None

        changed = False
        valid_entries: list[dict[str, Any]] = []
        if data is not None:
            seen: set[str] = set()
            for item in data["projects"]:
                if not isinstance(item, dict):
                    changed = True
                    continue
                pid = str(item.get("id") or "").strip()
                if not pid or pid in seen:
                    changed = True
                    continue
                try:
                    pdir = self._dir_for_id(user_root, pid)
                except ValueError:
                    changed = True
                    continue
                if not self._has_db(pdir):
                    changed = True
                    continue
                seen.add(pid)
                valid_entries.append(
                    {
                        "id": pid,
                        "name": str(item.get("name") or pid).strip() or pid,
                        "created_at": str(item.get("created_at") or utc_now_iso()),
                    }
                )

        if not valid_entries:
            if not self._has_db(user_root):
                SoundForgeService.init_project(
                    user_root,
                    project_name="기본 프로젝트",
                    default_preset="unity_3d_sfx",
                )
            default_name = "기본 프로젝트"
            try:
                bible_name = SoundForgeService.open(user_root).get_audio_bible().project_name
                if bible_name and bible_name.strip():
                    default_name = bible_name.strip()
            except Exception:
                pass
            valid_entries = [
                {
                    "id": "default",
                    "name": default_name,
                    "created_at": utc_now_iso(),
                }
            ]
            data = {"active_project_id": "default", "projects": valid_entries}
            changed = True
        else:
            active_id = str((data or {}).get("active_project_id") or "")
            valid_ids = {e["id"] for e in valid_entries}
            if active_id not in valid_ids:
                active_id = valid_entries[0]["id"]
                changed = True
            data = {"active_project_id": active_id, "projects": valid_entries}

        if changed or not reg_path.is_file():
            self._save_unlocked(user_root, data)
        return data

    def resolve_project(
        self,
        user_root: Path,
        requested_id: str | None = None,
    ) -> tuple[str, Path]:
        """Resolve `(project_id, project_dir)` for a request, falling back to active project."""
        with self._lock:
            data = self._load_or_init_unlocked(user_root)
            valid_ids = {e["id"] for e in data["projects"]}
            req = (requested_id or "").strip()
            pid = req if req in valid_ids else data["active_project_id"]
            return pid, self._dir_for_id(user_root, pid)

    def create_project(
        self,
        user_root: Path,
        name: str,
        *,
        genre: str = "",
        init_callback: Callable[[Path], None] | None = None,
    ) -> dict[str, Any]:
        """Create a brand-new isolated game project and make it active."""
        clean_name = _validate_project_name(name)
        clean_genre = genre.strip()
        with self._lock:
            data = self._load_or_init_unlocked(user_root)
            existing_ids = {e["id"] for e in data["projects"]}
            pid = _slugify_project_id(clean_name, existing_ids)
            proj_dir = self._dir_for_id(user_root, pid)
            proj_dir.mkdir(parents=True, exist_ok=True)

            # Capture worker config from current active project to inherit seamlessly
            inherited_worker = None
            try:
                cur_dir = self._dir_for_id(user_root, data["active_project_id"])
                if self._has_db(cur_dir):
                    inherited_worker = SoundForgeService.open(cur_dir).get_config().worker
            except Exception:
                inherited_worker = None

            SoundForgeService.init_project(
                proj_dir,
                project_name=clean_name,
                genre=clean_genre or "Action RPG",
                default_preset="unity_3d_sfx",
            )
            if inherited_worker is not None:
                SoundForgeService.open(proj_dir).update_worker_config(
                    mode=inherited_worker.mode,
                    worker_url=inherited_worker.worker_url,
                    sfx_provider=inherited_worker.sfx_provider,
                    bgm_provider=inherited_worker.bgm_provider,
                )
            if init_callback is not None:
                init_callback(proj_dir)

            entry = {
                "id": pid,
                "name": clean_name,
                "created_at": utc_now_iso(),
            }
            data["projects"].append(entry)
            data["active_project_id"] = pid
            self._save_unlocked(user_root, data)
            return dict(entry)

    def select_project(self, user_root: Path, project_id: str) -> dict[str, Any]:
        """Persist `project_id` as the active project for this workspace."""
        with self._lock:
            data = self._load_or_init_unlocked(user_root)
            for entry in data["projects"]:
                if entry["id"] == project_id:
                    data["active_project_id"] = project_id
                    self._save_unlocked(user_root, data)
                    return dict(entry)
            raise KeyError(f"Project '{project_id}' not found.")

    def rename_project(self, user_root: Path, project_id: str, new_name: str) -> dict[str, Any]:
        """Rename a project in both the registry and its Audio Bible."""
        clean_name = _validate_project_name(new_name)
        with self._lock:
            data = self._load_or_init_unlocked(user_root)
            for entry in data["projects"]:
                if entry["id"] == project_id:
                    entry["name"] = clean_name
                    pdir = self._dir_for_id(user_root, project_id)
                    if self._has_db(pdir):
                        SoundForgeService.open(pdir).update_audio_bible(project_name=clean_name)
                    self._save_unlocked(user_root, data)
                    return dict(entry)
            raise KeyError(f"Project '{project_id}' not found.")

    def delete_project(self, user_root: Path, project_id: str) -> dict[str, Any]:
        """Delete a game project and its isolated workspace (must keep at least 1 project)."""
        with self._lock:
            data = self._load_or_init_unlocked(user_root)
            matches = [e for e in data["projects"] if e["id"] == project_id]
            if not matches:
                raise KeyError(f"Project '{project_id}' not found.")
            if len(data["projects"]) <= 1:
                raise ValueError("최소 1개의 게임 프로젝트는 유지해야 합니다.")

            remaining = [e for e in data["projects"] if e["id"] != project_id]
            next_active = data["active_project_id"]
            if next_active == project_id:
                next_active = remaining[0]["id"]
            data["projects"] = remaining
            data["active_project_id"] = next_active
            self._save_unlocked(user_root, data)

            if project_id == "default":
                agent_dir = (user_root / ".sound-agent").resolve()
                for child_name in (
                    "state.sqlite",
                    "state.sqlite-wal",
                    "state.sqlite-shm",
                    "audio-bible.yaml",
                    "preferences.yaml",
                    "game-profile.yaml",
                    "manifest.json",
                    "config.yaml",
                ):
                    p = agent_dir / child_name
                    if p.is_file():
                        try:
                            p.unlink()
                        except OSError:
                            pass
                for dir_name in ("workspace", "game_docs"):
                    d = agent_dir / dir_name
                    if d.is_dir():
                        shutil.rmtree(d, ignore_errors=True)
            else:
                pdir = self._dir_for_id(user_root, project_id)
                if pdir.is_dir():
                    shutil.rmtree(pdir, ignore_errors=True)

            return {
                "deleted_project_id": project_id,
                "active_project_id": next_active,
            }

    def list_projects_with_trees(self, user_root: Path) -> tuple[str, list[dict[str, Any]]]:
        """Return `(active_project_id, projects_with_nested_trees)` for sidebar tree rendering."""
        with self._lock:
            data = self._load_or_init_unlocked(user_root)
            active_id = str(data["active_project_id"])
            entries = [dict(e) for e in data["projects"]]

        result: list[dict[str, Any]] = []
        for entry in entries:
            pid = entry["id"]
            try:
                pdir = self._dir_for_id(user_root, pid)
                if not self._has_db(pdir):
                    continue
                svc = SoundForgeService.open(pdir)
                bible = svc.get_audio_bible()
                tree = svc.list_versions()
                docs = svc.list_game_docs()
                sets = tree.get("sets") or []
                ver_count = sum(
                    len(a.get("versions") or [])
                    for s in sets
                    for a in (s.get("assets") or [])
                )
                result.append(
                    {
                        "id": pid,
                        "name": entry["name"],
                        "genre": bible.genre,
                        "created_at": entry["created_at"],
                        "doc_count": len(docs),
                        "set_count": len(sets),
                        "version_count": ver_count,
                        "tree": tree,
                    }
                )
            except Exception:
                continue
        return active_id, result
