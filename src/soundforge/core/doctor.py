"""Environment diagnostics (`soundforge doctor`) for Phase 1A+ onboarding."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class DiagnosticCheck:
    """Result of a single environment check."""

    name: str
    ok: bool
    required: bool
    detail: str


def _first_line(cmd: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = (completed.stdout or completed.stderr).strip()
    return output.splitlines()[0] if output else None


def run_diagnostics() -> list[DiagnosticCheck]:
    """Run local environment health checks for client DSP/QA and optional worker readiness."""
    checks: list[DiagnosticCheck] = []

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(
        DiagnosticCheck(
            name="Python (>=3.11)",
            ok=sys.version_info >= (3, 11),
            required=True,
            detail=f"{py_ver} ({platform.system()} {platform.machine()})",
        )
    )

    for binary in ("ffmpeg", "ffprobe"):
        path = shutil.which(binary)
        ver = _first_line([path, "-version"]) if path else None
        checks.append(
            DiagnosticCheck(
                name=binary,
                ok=bool(path and ver),
                required=True,
                detail=ver or "Not found in PATH",
            )
        )

    for pkg in ("numpy", "scipy", "soundfile", "pydantic", "yaml", "typer"):
        found = importlib.util.find_spec(pkg) is not None
        checks.append(
            DiagnosticCheck(
                name=f"python:{pkg}",
                ok=found,
                required=True,
                detail="Installed" if found else "Missing (run pip install -e .[dev])",
            )
        )

    for opt_pkg, purpose in (
        ("pyloudnorm", "Integrated LUFS measurement"),
        ("transformers", "Optional CLAP 512D audio-text texture embeddings"),
    ):
        found = importlib.util.find_spec(opt_pkg) is not None
        checks.append(
            DiagnosticCheck(
                name=f"python:{opt_pkg}",
                ok=found,
                required=False,
                detail=f"Installed ({purpose})" if found else f"Optional — {purpose}",
            )
        )

    hf_token_set = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    checks.append(
        DiagnosticCheck(
            name="HF_TOKEN (Stable Audio Open Small)",
            ok=hf_token_set,
            required=False,
            detail=(
                "Configured in environment/.env"
                if hf_token_set
                else "Not set (add HF_TOKEN=... to .env for Stable Audio Open Small)"
            ),
        )
    )

    ml_ready = (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("stable_audio_tools") is not None
    )
    checks.append(
        DiagnosticCheck(
            name="Worker ML (torch + stable_audio_tools)",
            ok=ml_ready,
            required=False,
            detail=(
                "Installed (CPU/GPU inference ready)"
                if ml_ready
                else "Not installed (connect remote Modal GPU worker URL in Settings)"
            ),
        )
    )

    nvidia_smi = shutil.which("nvidia-smi")
    gpu_info = (
        _first_line(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader",
            ]
        )
        if nvidia_smi
        else None
    )
    checks.append(
        DiagnosticCheck(
            name="NVIDIA GPU (Optional for Local Worker)",
            ok=bool(gpu_info),
            required=False,
            detail=gpu_info or "Not detected (client DSP/QA runs on CPU; worker can run remotely)",
        )
    )

    return checks
