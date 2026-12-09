"""Project-local `.sound-agent/` lifecycle, YAML I/O, and `.gitignore` hygiene."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from soundforge.core.models import (
    AudioBible,
    GameProfile,
    PreferenceProfile,
    ProjectConfig,
    utc_now_iso,
)
from soundforge.core.presets import get_preset

AGENT_DIR_NAME = ".sound-agent"
AUDIO_BIBLE_FILE = "audio-bible.yaml"
CONFIG_FILE = "config.yaml"
PREFERENCES_FILE = "preferences.yaml"
GAME_PROFILE_FILE = "game-profile.yaml"
DB_FILE = "state.sqlite"
MANIFEST_FILE = "manifest.json"
WORKSPACE_DIR = "workspace"

GITIGNORE_HEADER = "# SoundForge Agent runtime workspace (auto-managed)"
GITIGNORE_ENTRIES: tuple[str, ...] = (
    ".sound-agent/state.sqlite",
    ".sound-agent/state.sqlite-wal",
    ".sound-agent/state.sqlite-shm",
    ".sound-agent/manifest.json",
    ".sound-agent/workspace/",
    ".sound-agent/game_docs/",
)


class ProjectNotInitializedError(FileNotFoundError):
    """Raised when a command runs outside an initialized `.sound-agent/` project."""


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved filesystem layout for a game project managed by SoundForge."""

    root: Path
    agent_dir: Path
    audio_bible: Path
    config: Path
    preferences: Path
    game_profile: Path
    db: Path
    manifest: Path
    workspace: Path

    @classmethod
    def from_root(cls, root: Path) -> ProjectPaths:
        resolved_root = root.resolve()
        agent_dir = resolved_root / AGENT_DIR_NAME
        return cls(
            root=resolved_root,
            agent_dir=agent_dir,
            audio_bible=agent_dir / AUDIO_BIBLE_FILE,
            config=agent_dir / CONFIG_FILE,
            preferences=agent_dir / PREFERENCES_FILE,
            game_profile=agent_dir / GAME_PROFILE_FILE,
            db=agent_dir / DB_FILE,
            manifest=agent_dir / MANIFEST_FILE,
            workspace=agent_dir / WORKSPACE_DIR,
        )


def find_project_root(start: Path | None = None) -> Path:
    """Locate the nearest ancestor directory containing `.sound-agent/`."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / AGENT_DIR_NAME).is_dir():
            return candidate
    raise ProjectNotInitializedError(
        f"No '{AGENT_DIR_NAME}' directory found from '{current}'. "
        "Run 'soundforge init' in your game project root first."
    )


def ensure_gitignore(project_root: Path) -> bool:
    """Idempotently add SoundForge runtime artifacts to the project's `.gitignore`."""
    gitignore_path = project_root / ".gitignore"
    existing_lines: list[str] = []
    if gitignore_path.exists():
        existing_lines = gitignore_path.read_text(encoding="utf-8").splitlines()

    existing_set = {line.strip() for line in existing_lines}
    missing = [entry for entry in GITIGNORE_ENTRIES if entry not in existing_set]
    if not missing:
        return False

    new_lines = list(existing_lines)
    if new_lines and new_lines[-1].strip() != "":
        new_lines.append("")
    if GITIGNORE_HEADER not in existing_set:
        new_lines.append(GITIGNORE_HEADER)
    new_lines.extend(missing)
    gitignore_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return True


def save_audio_bible(paths: ProjectPaths, bible: AudioBible) -> None:
    """Persist AudioBible to `.sound-agent/audio-bible.yaml`."""
    paths.agent_dir.mkdir(parents=True, exist_ok=True)
    data = bible.model_dump(mode="json")
    paths.audio_bible.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def load_audio_bible(paths: ProjectPaths) -> AudioBible:
    """Load AudioBible from `.sound-agent/audio-bible.yaml`."""
    if not paths.audio_bible.exists():
        raise ProjectNotInitializedError(
            f"Missing '{paths.audio_bible}'. Run 'soundforge init' first."
        )
    raw = yaml.safe_load(paths.audio_bible.read_text(encoding="utf-8")) or {}
    return AudioBible.model_validate(raw)


def save_project_config(paths: ProjectPaths, config: ProjectConfig) -> None:
    """Persist ProjectConfig to `.sound-agent/config.yaml`."""
    paths.agent_dir.mkdir(parents=True, exist_ok=True)
    data = config.model_dump(mode="json")
    paths.config.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def load_project_config(paths: ProjectPaths) -> ProjectConfig:
    """Load ProjectConfig from `.sound-agent/config.yaml`."""
    if not paths.config.exists():
        raise ProjectNotInitializedError(f"Missing '{paths.config}'. Run 'soundforge init' first.")
    raw = yaml.safe_load(paths.config.read_text(encoding="utf-8")) or {}
    return ProjectConfig.model_validate(raw)


def save_preferences(paths: ProjectPaths, profile: PreferenceProfile) -> None:
    """Persist project-shared PreferenceProfile to `.sound-agent/preferences.yaml`."""
    paths.agent_dir.mkdir(parents=True, exist_ok=True)
    data = profile.model_dump(mode="json")
    paths.preferences.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def load_preferences(paths: ProjectPaths) -> PreferenceProfile:
    """Load PreferenceProfile from `.sound-agent/preferences.yaml` (default if missing)."""
    if not paths.preferences.exists():
        return PreferenceProfile()
    raw = yaml.safe_load(paths.preferences.read_text(encoding="utf-8")) or {}
    return PreferenceProfile.model_validate(raw)


def save_game_profile(paths: ProjectPaths, profile: GameProfile) -> None:
    """Persist GameProfile to `.sound-agent/game-profile.yaml`."""
    paths.agent_dir.mkdir(parents=True, exist_ok=True)
    data = profile.model_dump(mode="json")
    paths.game_profile.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def load_game_profile(paths: ProjectPaths) -> GameProfile | None:
    """Load GameProfile from `.sound-agent/game-profile.yaml` if analyzed/saved."""
    if not paths.game_profile.exists():
        return None
    raw = yaml.safe_load(paths.game_profile.read_text(encoding="utf-8")) or {}
    return GameProfile.model_validate(raw)


def init_project_files(
    project_root: Path,
    *,
    project_name: str | None = None,
    genre: str = "",
    output_dir: str = "Assets/Audio",
    default_preset: str = "unity_3d_sfx",
    commercial_only: bool = True,
) -> tuple[ProjectPaths, AudioBible, ProjectConfig, bool]:
    """Initialize `.sound-agent/` directory, YAML configs, workspace dir, and `.gitignore`."""
    get_preset(default_preset)  # Fail fast on invalid preset
    paths = ProjectPaths.from_root(project_root)
    paths.agent_dir.mkdir(parents=True, exist_ok=True)
    paths.workspace.mkdir(parents=True, exist_ok=True)

    if paths.audio_bible.exists():
        bible = load_audio_bible(paths)
    else:
        bible = AudioBible(
            revision=1,
            project_name=project_name or paths.root.name,
            genre=genre,
            default_output_dir=output_dir,
            default_preset=default_preset,
            updated_at=utc_now_iso(),
        )
        save_audio_bible(paths, bible)

    if paths.config.exists():
        config = load_project_config(paths)
    else:
        config = ProjectConfig(
            commercial_only=commercial_only,
            default_output_dir=output_dir,
            default_preset=default_preset,
        )
        save_project_config(paths, config)

    if not paths.preferences.exists():
        save_preferences(paths, PreferenceProfile(updated_at=utc_now_iso()))

    gitignore_updated = ensure_gitignore(paths.root)
    return paths, bible, config, gitignore_updated
