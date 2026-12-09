"""Lightweight `.env` loader so double-clicking start_studio.bat picks up HF_TOKEN/API keys."""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv_file(env_path: Path | None = None, *, override: bool = False) -> Path | None:
    """Load KEY=VALUE pairs from `.env` (optionally overriding existing env vars)."""
    candidates: list[Path] = []
    if env_path is not None:
        candidates.append(env_path)
    else:
        candidates.append(Path.cwd() / ".env")
        # Repo root fallback (src/soundforge/core/env.py -> 3 parents up)
        repo_env = Path(__file__).resolve().parents[3] / ".env"
        if repo_env not in candidates:
            candidates.append(repo_env)

    for candidate in candidates:
        if not candidate.is_file():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and (override or key not in os.environ):
                os.environ[key] = val
        return candidate
    return None
