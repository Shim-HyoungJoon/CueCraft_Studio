"""Local Web Studio FastAPI server (127.0.0.1 loopback only).

Provides Suno/ElevenLabs-style prompt generation, interactive waveform trimming,
equal-level A/B comparison, approval, Unity-safe export, and compliance reporting
all backed by the exact same SoundForgeService and SQLite WAL ledger used by MCP/CLI.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from contextvars import ContextVar
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from soundforge.core.exporter import ExportError
from soundforge.core.generation import PromptGuardrailError
from soundforge.core.models import ArtStyle, ProcessOptions, TargetPlatform
from soundforge.core.presets import BUILTIN_PRESETS
from soundforge.core.qa import decode_audio_samples, probe_audio_metadata
from soundforge.core.recommender import infer_modality_from_prompt
from soundforge.core.service import SoundForgeService
from soundforge.core.storage import BudgetExceededError, IdempotencyConflictError
from soundforge.core.translator import translate_sound_prompts_batch
from soundforge.providers.base import CommercialPolicyError
from soundforge.providers.worker_client import WORKER_MODEL_CATALOG
from soundforge.web.projects import ProjectRegistry

STATIC_DIR = Path(__file__).parent / "static"


class LoginRequest(BaseModel):
    username: str = ""
    password: str = ""


class CreateProjectRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    genre: str = ""


class RenameProjectRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)


class RenameDisplayNameRequest(BaseModel):
    display_name: str = Field(..., min_length=1, max_length=100)


class UpdateBibleRequest(BaseModel):
    genre: str | None = None
    tone_keywords: list[str] | None = None
    materials_and_instruments: list[str] | None = None
    attack_and_reverb_notes: str | None = None
    forbidden_elements: list[str] | None = None
    default_output_dir: str | None = None
    default_preset: str | None = None


class SmartEstimateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    count: int = Field(default=1, ge=1, le=5)
    duration_sec: float | None = Field(default=None, gt=0.0, le=300.0)
    modality_override: Literal["sfx", "bgm", "ambience"] | None = None
    provider_override: str | None = None
    preset_id: str | None = None
    set_slug: str | None = None
    bpm: int | None = Field(default=None, ge=40, le=240)
    loop_crossfade_ms: float | None = Field(default=None, ge=0.0, le=5000.0)
    oversample_factor: int | None = Field(default=None, ge=1, le=3)
    allow_paid_oversample: bool | None = None
    quality_mode: Literal["ultra", "high", "fast"] | None = None
    reference_version_id: str | None = None
    use_pinned_anchor: bool = False


class BatchEstimateItemRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    count: int = Field(default=1, ge=1, le=3)
    duration_sec: float | None = Field(default=None, gt=0.0, le=300.0)
    modality_override: Literal["sfx", "bgm", "ambience"] | None = None


class BatchEstimateRequest(BaseModel):
    items: list[BatchEstimateItemRequest] = Field(..., min_length=1, max_length=20)


class EstimateSfxRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    set_slug: str | None = None
    count: int = Field(default=3, ge=1, le=10)
    duration_sec: float = Field(default=1.5, gt=0.0, le=47.0)
    preset_id: str | None = None
    provider_override: str | None = None
    export_subdir: str | None = None
    oversample_factor: int = Field(default=1, ge=1, le=3)
    allow_paid_oversample: bool = False


class ExecuteSfxRequest(BaseModel):
    quote_id: str
    request_key: str | None = None
    seed_base: int | None = None


class EstimateBgmRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    set_slug: str | None = None
    count: int = Field(default=1, ge=1, le=5)
    duration_sec: float = Field(default=36.0, ge=2.0, le=300.0)
    bpm: int | None = Field(default=None, ge=40, le=240)
    instrumental: bool = True
    loop_crossfade_ms: float | None = Field(default=None, ge=0.0, le=5000.0)
    preset_id: str = "bgm_master_wav"
    provider_override: str | None = None
    export_subdir: str | None = None
    quality_mode: Literal["ultra", "high", "fast"] = "ultra"
    oversample_factor: int = Field(default=1, ge=1, le=3)
    allow_paid_oversample: bool = False
    task_type: Literal["text2music", "cover", "repaint"] = "text2music"
    reference_version_id: str | None = None
    use_pinned_anchor: bool = False
    source_version_id: str | None = None
    audio_cover_strength: float = Field(default=0.72, ge=0.15, le=1.0)
    repainting_start_sec: float | None = Field(default=None, ge=0.0)
    repainting_end_sec: float | None = Field(default=None, gt=0.0)


class RemasterVersionRequest(BaseModel):
    quality_mode: Literal["ultra", "high", "fast"] = "ultra"
    audio_cover_strength: float = Field(default=0.72, ge=0.15, le=1.0)
    prompt_override: str | None = None


class RepaintVersionRequest(BaseModel):
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    prompt_override: str | None = None
    quality_mode: Literal["ultra", "high", "fast"] = "ultra"


class UpdateWorkerConfigRequest(BaseModel):
    mode: Literal["local", "remote", "api"] | None = None
    worker_url: str | None = None
    sfx_provider: str | None = None
    bgm_provider: str | None = None


class ProcessVersionRequest(BaseModel):
    start_ms: float | None = None
    end_ms: float | None = None
    fade_in_ms: float | None = None
    fade_out_ms: float | None = None
    gain_db: float | None = None
    attenuate_peak_to_preset: bool = False
    loop_crossfade_ms: float | None = None
    target_lufs: float | None = None
    use_loudnorm: bool = False
    true_peak_limit_dbtp: float | None = None
    highpass_hz: float | None = None
    mono_below_hz: float | None = None
    lowpass_hz: float | None = None
    eq_low_db: float | None = None
    eq_mid_db: float | None = None
    eq_high_db: float | None = None
    eq_low_hz: float = 120.0
    eq_mid_hz: float = 1200.0
    eq_high_hz: float = 4800.0
    comp_threshold_db: float | None = None
    comp_ratio: float | None = None
    comp_attack_ms: float = 10.0
    comp_release_ms: float = 120.0
    comp_makeup_db: float = 0.0
    deharsh_amount: float | None = None
    room_size: float | None = None
    room_mix: float | None = None
    preset_id: str | None = None


class ReviewVersionRequest(BaseModel):
    approve: bool
    note: str = ""
    tags: list[str] = Field(default_factory=list)


class UpdatePreferenceRuleRequest(BaseModel):
    enabled: bool | None = None
    pinned: bool | None = None


class ResetPreferencesRequest(BaseModel):
    clear_history: bool = False


class PromotePreferenceRuleRequest(BaseModel):
    rule_id: str


class SetPreferencesEnabledRequest(BaseModel):
    enabled: bool


class UpdateHubConfigRequest(BaseModel):
    enabled: bool | None = None
    hub_url: str | None = None
    share_anonymous_signals: bool | None = None
    share_generated_audio_for_training: bool | None = None
    auto_sync: bool | None = None


class AnalyzeProfileRequest(BaseModel):
    user_description: str = ""
    apply_to_bible: bool = False


class UpdateGameProfileRequest(BaseModel):
    primary_genre: str | None = None
    sub_genres: list[str] | None = None
    setting_era: str | None = None
    art_style: ArtStyle | None = None
    target_platform: TargetPlatform | None = None
    confirmed_by_user: bool | None = None


class RecommendPlanRequest(BaseModel):
    scene_or_prompt: str = Field(..., min_length=1)
    modality: Literal["sfx", "bgm", "ambience"] = "bgm"
    allow_cc_by: bool = True


class PinAnchorRequest(BaseModel):
    version_id: str
    note: str = ""


class ExportVersionRequest(BaseModel):
    target_rel_path: str | None = None
    preset_id: str | None = None
    force: bool = False


def _compute_waveform_peaks(audio_path: Path, buckets: int = 360) -> dict[str, Any]:
    """Compute lightweight min/max peak envelopes for high-DPI canvas rendering."""
    probe = probe_audio_metadata(audio_path)
    samples, sr = decode_audio_samples(audio_path, probe)
    mono = np.mean(samples, axis=1) if samples.ndim == 2 else samples
    total = int(mono.shape[0])
    duration_ms = round((total / sr) * 1000.0, 2) if sr > 0 else float(probe.duration_ms)
    if total == 0:
        return {"duration_ms": 0.0, "sample_rate": sr, "peaks": []}

    count = max(32, min(buckets, total))
    edges = np.linspace(0, total, count + 1, dtype=int)
    peaks: list[float] = []
    for i in range(count):
        seg = mono[edges[i] : edges[i + 1]]
        val = float(np.max(np.abs(seg))) if seg.size > 0 else 0.0
        peaks.append(round(val if math.isfinite(val) else 0.0, 4))
    return {"duration_ms": duration_ms, "sample_rate": sr, "peaks": peaks}


_AUTH_COOKIE_NAME = "cuecraft_auth"
_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,23}$")
_PUBLIC_STATIC_ICONS: dict[str, tuple[str, str]] = {
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
    "/static/favicon-32.png": ("favicon-32.png", "image/png"),
    "/static/icon-192.png": ("icon-192.png", "image/png"),
    "/static/icon-512.png": ("icon-512.png", "image/png"),
}


def _normalize_username(raw: str) -> str:
    cleaned = raw.strip().lower()
    if not _USERNAME_RE.match(cleaned):
        raise ValueError(
            "아이디는 영문 소문자·숫자로 시작하는 2~24자(영문, 숫자, -, _)만 사용할 수 있습니다."
        )
    return cleaned


def _parse_studio_users(raw: str) -> dict[str, str]:
    users: dict[str, str] = {}
    for entry in raw.split(","):
        item = entry.strip()
        if not item or ":" not in item:
            continue
        uname_raw, pw = item.split(":", 1)
        try:
            uname = _normalize_username(uname_raw)
        except ValueError:
            continue
        if pw.strip():
            users[uname] = pw.strip()
    return users


def _render_login_html(*, multi_user: bool, require_password: bool = True) -> str:
    subtitle = (
        "본인 아이디와 팀 비밀번호를 입력하면 나만의 독립 작업 공간으로 입장합니다."
        if multi_user and require_password
        else (
            "본인 아이디를 입력하면 나만의 독립 작업 공간으로 입장합니다."
            if multi_user
            else "팀 전용 접속 비밀번호를 입력하면 AI 게임 사운드 스튜디오로 입장합니다."
        )
    )
    user_field = (
        """    <label class="lbl" for="uname">아이디 (닉네임)</label>
    <input id="uname" type="text" autocomplete="username"
           placeholder="예: shj, minsu (영문·숫자 2~24자)" autofocus required />
"""
        if multi_user
        else ""
    )
    pw_autofocus = "" if multi_user else " autofocus"
    pw_field = (
        f"""    <label class="lbl" for="pw">팀 비밀번호</label>
    <input id="pw" type="password" autocomplete="current-password"
           placeholder="팀 비밀번호 입력"{pw_autofocus} required />
"""
        if require_password
        else ""
    )
    hint_block = (
        """    <div class="hint">
      같은 아이디로 다시 로그인하면 내가 만든 사운드·기획서·취향 학습 기록이 그대로 유지됩니다.
    </div>
"""
        if multi_user
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CueCraft Studio — 팀 로그인</title>
  <link rel="icon" href="/favicon.ico?v=2" sizes="any" />
  <link rel="icon" type="image/png" sizes="32x32" href="/static/favicon-32.png?v=2" />
  <link rel="apple-touch-icon" href="/static/icon-192.png?v=2" />
  <style>
    :root {{ color-scheme: dark; }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; min-height: 100vh; display: grid; place-items: center;
      background: #09090b; color: #f4f4f5;
      font-family: "Pretendard Variable", "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    .card {{
      width: min(390px, 92vw); padding: 28px; border-radius: 16px;
      background: #111114; border: 1px solid rgba(255,255,255,0.1);
      box-shadow: 0 24px 60px rgba(0,0,0,0.55);
    }}
    .brand {{ display: flex; align-items: center; gap: 10px; margin-bottom: 18px; }}
    .logo {{
      width: 36px; height: 36px; border-radius: 9px; overflow: hidden; flex-shrink: 0;
      border: 1px solid rgba(165,180,252,0.28); background: #09090b;
    }}
    .logo img {{ width: 100%; height: 100%; display: block; object-fit: cover; }}
    h1 {{ font-size: 16px; margin: 0; font-weight: 650; letter-spacing: -0.02em; }}
    p {{ font-size: 12.5px; color: #b8b8c2; margin: 0 0 18px; line-height: 1.5; }}
    .lbl {{ display: block; font-size: 11.5px; color: #a1a1aa; margin: 0 0 6px; font-weight: 500; }}
    input {{
      width: 100%; padding: 10px 12px; border-radius: 9px; font-size: 13.5px;
      background: #18181c; color: #f4f4f5; border: 1px solid rgba(255,255,255,0.14);
      outline: none; margin-bottom: 12px;
    }}
    input:focus {{ border-color: rgba(129,140,248,0.75); }}
    button {{
      width: 100%; padding: 10px 14px; border-radius: 9px; font-size: 13px; font-weight: 600;
      background: #f4f4f5; color: #09090b; border: none; cursor: pointer; margin-top: 2px;
    }}
    button:hover {{ background: #e4e4e7; }}
    .hint {{ font-size: 11.5px; color: #8c8c96; margin-top: 12px; line-height: 1.45; }}
    #err {{
      color: #fb7185; font-size: 12px; min-height: 18px; margin-top: 10px; line-height: 1.4;
    }}
  </style>
</head>
<body>
  <form class="card" onsubmit="submitLogin(event)">
    <div class="brand">
      <div class="logo">
        <img src="/static/icon-192.png?v=2" alt="CueCraft Studio" width="36" height="36" />
      </div>
      <h1>CueCraft Studio</h1>
    </div>
    <p>{subtitle}</p>
{user_field}{pw_field}    <button type="submit">입장하기</button>
{hint_block}    <div id="err"></div>
  </form>
  <script>
    const MULTI_USER = {"true" if multi_user else "false"};
    (function initLoginForm() {{
      if (!MULTI_USER) return;
      try {{
        const saved = localStorage.getItem("cuecraft_last_user");
        const u = document.getElementById("uname");
        if (saved && u) {{
          u.value = saved;
          const p = document.getElementById("pw");
          if (p) p.focus();
        }}
      }} catch {{}}
    }})();
    async function submitLogin(e) {{
      e.preventDefault();
      const err = document.getElementById("err");
      err.textContent = "";
      const uEl = document.getElementById("uname");
      const pEl = document.getElementById("pw");
      const username = uEl ? uEl.value.trim() : "";
      const password = pEl ? pEl.value : "";
      const resp = await fetch("/api/auth/login", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ username, password }}),
      }});
      if (resp.ok) {{
        if (MULTI_USER && username) {{
          try {{ localStorage.setItem("cuecraft_last_user", username.toLowerCase()); }} catch {{}}
        }}
        window.location.href = "/";
      }} else {{
        let msg = "로그인 정보를 확인해주세요.";
        try {{
          const data = await resp.json();
          if (data && data.detail) msg = data.detail;
        }} catch {{}}
        err.textContent = msg;
      }}
    }}
  </script>
</body>
</html>"""


def _auth_token_for(password: str) -> str:
    return hmac.new(
        password.encode("utf-8"),
        b"cuecraft-studio-session-v1",
        hashlib.sha256,
    ).hexdigest()


def _make_user_token(secret: str, username: str) -> str:
    sig = hmac.new(
        secret.encode("utf-8"),
        f"cuecraft-user-v2:{username}".encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"{username}.{sig}"


def _verify_user_token(secret: str, cookie_val: str) -> str | None:
    if not cookie_val or "." not in cookie_val:
        return None
    username, _sig = cookie_val.split(".", 1)
    if not _USERNAME_RE.match(username):
        return None
    expected = _make_user_token(secret, username)
    if hmac.compare_digest(cookie_val, expected):
        return username
    return None


def create_web_app(
    project_root: Path,
    *,
    worker_http_client: httpx.Client | None = None,
    hosted_mode: bool | None = None,
    access_password: str | None = None,
    on_state_mutated: Callable[[], None] | None = None,
    multi_user_root: Path | None = None,
    on_init_user_workspace: Callable[[Path, str], None] | None = None,
    user_passwords: dict[str, str] | None = None,
) -> FastAPI:
    """Create the CueCraft Studio FastAPI application bound to project_root (or per-user dirs)."""
    is_hosted = (
        hosted_mode
        if hosted_mode is not None
        else os.environ.get("SOUNDFORGE_HOSTED_MODE", "").strip().lower() in ("1", "true", "yes")
    )
    effective_password = (
        access_password
        if access_password is not None
        else os.environ.get("STUDIO_PASSWORD", "")
    ).strip()
    effective_user_map = (
        dict(user_passwords)
        if user_passwords is not None
        else _parse_studio_users(os.environ.get("STUDIO_USERS", ""))
    )
    is_multi_user = multi_user_root is not None
    require_password = bool(effective_password or effective_user_map)
    auth_enabled = bool(is_multi_user or require_password)
    expected_token = _auth_token_for(effective_password) if effective_password else ""
    signing_secret = (
        effective_password
        or "|".join(f"{k}={v}" for k, v in sorted(effective_user_map.items()))
        or os.environ.get("STUDIO_COOKIE_SECRET", "cuecraft-multi-user-session-secret")
    )
    login_html = _render_login_html(multi_user=is_multi_user, require_password=require_password)

    project_registry = ProjectRegistry()
    current_user_root: ContextVar[Path | None] = ContextVar(
        "cuecraft_current_user_root", default=None
    )
    current_project_root: ContextVar[Path | None] = ContextVar(
        "cuecraft_current_project_root", default=None
    )
    current_project_id: ContextVar[str] = ContextVar(
        "cuecraft_current_project_id", default="default"
    )
    current_username: ContextVar[str | None] = ContextVar(
        "cuecraft_current_username", default=None
    )
    init_lock = threading.Lock()

    def _has_user_workspace(user_dir: Path) -> bool:
        agent = user_dir / ".sound-agent"
        return (agent / "state.sqlite").is_file() or (agent / "projects.json").is_file()

    def _ensure_user_workspace(username: str) -> Path:
        assert multi_user_root is not None
        base = multi_user_root.resolve()
        user_dir = (base / username).resolve()
        try:
            user_dir.relative_to(base)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="잘못된 아이디 경로입니다.") from exc

        if not _has_user_workspace(user_dir):
            with init_lock:
                if not _has_user_workspace(user_dir):
                    user_dir.mkdir(parents=True, exist_ok=True)
                    SoundForgeService.init_project(
                        user_dir,
                        project_name=f"CueCraft · {username}",
                        default_preset="unity_3d_sfx",
                    )
                    if on_init_user_workspace is not None:
                        on_init_user_workspace(user_dir, username)
                    if on_state_mutated is not None:
                        try:
                            on_state_mutated()
                        except Exception:
                            pass
        return user_dir

    web_app = FastAPI(
        title="CueCraft Studio",
        version="0.1.0",
        description="CueCraft Studio — game audio creation, waveform & EQ editing, QA & export.",
    )

    @web_app.middleware("http")
    async def auth_and_persist_middleware(request: Request, call_next: Any) -> Response:
        path = request.url.path
        user_root_tok = None
        root_tok = None
        pid_tok = None
        user_tok = None
        is_public_path = path in ("/api/auth/login", "/api/auth/logout", "/api/healthz") or (
            path in _PUBLIC_STATIC_ICONS
        )
        effective_user_root = project_root

        if (
            auth_enabled
            and path not in ("/api/auth/login", "/api/healthz")
            and path not in _PUBLIC_STATIC_ICONS
        ):
            cookie_val = request.cookies.get(_AUTH_COOKIE_NAME, "")
            if is_multi_user:
                username = _verify_user_token(signing_secret, cookie_val)
                if not username:
                    if path.startswith("/api/"):
                        return JSONResponse(
                            status_code=401, content={"detail": "Authentication required."}
                        )
                    return HTMLResponse(login_html, status_code=200)
                effective_user_root = _ensure_user_workspace(username)
                user_tok = current_username.set(username)
            elif effective_password:
                if not cookie_val or not hmac.compare_digest(cookie_val, expected_token):
                    if path.startswith("/api/"):
                        return JSONResponse(
                            status_code=401, content={"detail": "Authentication required."}
                        )
                    return HTMLResponse(login_html, status_code=200)

        if not is_public_path:
            user_root_tok = current_user_root.set(effective_user_root)
            req_pid = (
                request.headers.get("x-cuecraft-project")
                or request.query_params.get("project_id")
                or ""
            ).strip()
            resolved_pid, resolved_dir = project_registry.resolve_project(
                effective_user_root, req_pid or None
            )
            root_tok = current_project_root.set(resolved_dir)
            pid_tok = current_project_id.set(resolved_pid)

        try:
            response = await call_next(request)
        finally:
            if user_root_tok is not None:
                current_user_root.reset(user_root_tok)
            if root_tok is not None:
                current_project_root.reset(root_tok)
            if pid_tok is not None:
                current_project_id.reset(pid_tok)
            if user_tok is not None:
                current_username.reset(user_tok)

        if (
            on_state_mutated is not None
            and request.method in ("POST", "PUT", "PATCH", "DELETE")
            and not path.startswith("/api/auth/")
            and response.status_code < 400
        ):
            try:
                on_state_mutated()
            except Exception:
                pass
        return response

    def _user_root() -> Path:
        return current_user_root.get() or project_root

    def _svc() -> SoundForgeService:
        return SoundForgeService.open(current_project_root.get() or project_root)

    # ---- Async Background Job Queue (Non-blocking Generation & Real-Time Progress) ----
    _async_tasks: dict[str, dict[str, Any]] = {}
    _async_lock = threading.Lock()

    def _prune_async_tasks() -> None:
        now = time.time()
        expired = [
            tid
            for tid, info in _async_tasks.items()
            if info.get("status") != "running" and (now - float(info.get("updated_ts", now))) > 3600
        ]
        for tid in expired:
            _async_tasks.pop(tid, None)
        if len(_async_tasks) > 200:
            oldest = sorted(
                (
                    (float(info.get("updated_ts", 0.0)), tid)
                    for tid, info in _async_tasks.items()
                    if info.get("status") != "running"
                )
            )
            for _, tid in oldest[: max(0, len(_async_tasks) - 200)]:
                _async_tasks.pop(tid, None)

    def _start_async_task(
        *,
        kind: str,
        initial_stage: str,
        project_dir: Path,
        owner_user: str | None,
        runner: Callable[[SoundForgeService, Callable[[str, int, int], None]], Any],
    ) -> dict[str, Any]:
        task_id = f"tsk_{uuid.uuid4().hex[:12]}"
        now = time.time()
        record: dict[str, Any] = {
            "task_id": task_id,
            "kind": kind,
            "status": "running",
            "stage_ko": initial_stage,
            "done": 0,
            "total": 1,
            "job": None,
            "error": None,
            "owner_user": owner_user,
            "created_ts": now,
            "updated_ts": now,
        }
        with _async_lock:
            _prune_async_tasks()
            _async_tasks[task_id] = record

        def _on_progress(stage_ko: str, done: int, total: int) -> None:
            with _async_lock:
                entry = _async_tasks.get(task_id)
                if entry is not None:
                    entry["stage_ko"] = stage_ko
                    entry["done"] = int(done)
                    entry["total"] = max(1, int(total))
                    entry["updated_ts"] = time.time()

        def _worker_thread() -> None:
            try:
                bg_svc = SoundForgeService.open(project_dir)
                job = runner(bg_svc, _on_progress)
                job_dict = job.model_dump(mode="json") if hasattr(job, "model_dump") else job
                if on_state_mutated is not None:
                    try:
                        on_state_mutated()
                    except Exception:
                        pass
                with _async_lock:
                    entry = _async_tasks.get(task_id)
                    if entry is not None:
                        entry["status"] = "succeeded"
                        entry["stage_ko"] = "생성 및 스튜디오 마스터링 완료!"
                        entry["done"] = entry.get("total", 1)
                        entry["job"] = job_dict
                        entry["updated_ts"] = time.time()
            except Exception as exc:
                with _async_lock:
                    entry = _async_tasks.get(task_id)
                    if entry is not None:
                        entry["status"] = "failed"
                        entry["stage_ko"] = "생성 중 오류가 발생했습니다."
                        entry["error"] = str(exc)
                        entry["updated_ts"] = time.time()

        t = threading.Thread(target=_worker_thread, daemon=True, name=f"sf-job-{task_id}")
        t.start()
        return {
            "task_id": task_id,
            "kind": kind,
            "status": "running",
            "stage_ko": initial_stage,
            "done": 0,
            "total": 1,
        }

    @web_app.get("/api/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "hosted_mode": is_hosted,
            "auth_enabled": auth_enabled,
            "multi_user": is_multi_user,
        }

    @web_app.post("/api/auth/login")
    def auth_login(req: LoginRequest, request: Request) -> JSONResponse:
        if not auth_enabled:
            return JSONResponse({"authenticated": True})

        is_https = request.url.scheme == "https" or (
            request.headers.get("x-forwarded-proto", "").lower() == "https"
        )

        if is_multi_user:
            try:
                username = _normalize_username(req.username)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            if effective_user_map:
                user_pw = effective_user_map.get(username)
                if user_pw is not None:
                    if not hmac.compare_digest(req.password, user_pw):
                        raise HTTPException(
                            status_code=401, detail="비밀번호가 올바르지 않습니다."
                        )
                elif effective_password:
                    if not hmac.compare_digest(req.password, effective_password):
                        raise HTTPException(
                            status_code=401, detail="비밀번호가 올바르지 않습니다."
                        )
                else:
                    raise HTTPException(
                        status_code=401,
                        detail="등록되지 않은 아이디이거나 비밀번호가 올바르지 않습니다.",
                    )
            elif effective_password and not hmac.compare_digest(req.password, effective_password):
                raise HTTPException(status_code=401, detail="비밀번호가 올바르지 않습니다.")

            _ensure_user_workspace(username)
            cookie_val = _make_user_token(signing_secret, username)
            resp = JSONResponse({"authenticated": True, "username": username})
        else:
            if not hmac.compare_digest(req.password, effective_password):
                raise HTTPException(status_code=401, detail="비밀번호가 올바르지 않습니다.")
            cookie_val = expected_token
            resp = JSONResponse({"authenticated": True})

        resp.set_cookie(
            key=_AUTH_COOKIE_NAME,
            value=cookie_val,
            httponly=True,
            samesite="lax",
            secure=is_https,
            max_age=60 * 60 * 24 * 14,
            path="/",
        )
        return resp

    @web_app.post("/api/auth/logout")
    def auth_logout() -> JSONResponse:
        resp = JSONResponse({"authenticated": False})
        resp.delete_cookie(key=_AUTH_COOKIE_NAME, path="/")
        return resp

    @web_app.get("/favicon.ico")
    def favicon() -> FileResponse:
        icon_path = STATIC_DIR / "favicon.ico"
        if not icon_path.is_file():
            raise HTTPException(status_code=404, detail="Favicon not found.")
        return FileResponse(
            icon_path,
            media_type="image/x-icon",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @web_app.get("/static/{asset_name}")
    def static_icon(asset_name: str) -> FileResponse:
        spec = _PUBLIC_STATIC_ICONS.get(f"/static/{asset_name}")
        if spec is None:
            raise HTTPException(status_code=404, detail="Static asset not found.")
        filename, media_type = spec
        asset_path = STATIC_DIR / filename
        if not asset_path.is_file():
            raise HTTPException(status_code=404, detail="Static asset missing.")
        return FileResponse(
            asset_path,
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @web_app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @web_app.get("/api/projects")
    def list_projects() -> dict[str, Any]:
        active_id, projects = project_registry.list_projects_with_trees(_user_root())
        return {
            "active_project_id": current_project_id.get() or active_id,
            "projects": projects,
        }

    @web_app.post("/api/projects")
    def create_project(req: CreateProjectRequest) -> dict[str, Any]:
        uname = current_username.get() or "local"

        def _init_cb(proj_dir: Path) -> None:
            if on_init_user_workspace is not None:
                on_init_user_workspace(proj_dir, uname)

        try:
            entry = project_registry.create_project(
                _user_root(),
                req.name,
                genre=req.genre,
                init_callback=_init_cb,
            )
            return {"project": entry, "active_project_id": entry["id"]}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.post("/api/projects/{project_id}/select")
    def select_project(project_id: str) -> dict[str, Any]:
        try:
            entry = project_registry.select_project(_user_root(), project_id)
            return {"active_project_id": entry["id"], "project": entry}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @web_app.patch("/api/projects/{project_id}")
    def rename_project(project_id: str, req: RenameProjectRequest) -> dict[str, Any]:
        try:
            entry = project_registry.rename_project(_user_root(), project_id, req.name)
            return {"project": entry}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str) -> dict[str, Any]:
        try:
            return project_registry.delete_project(_user_root(), project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.get("/api/state")
    def get_state() -> dict[str, Any]:
        svc = _svc()
        bible = svc.get_audio_bible()
        config = svc.get_config()
        budget = svc.get_budget_summary()
        tree = svc.list_versions()
        active_id, projects = project_registry.list_projects_with_trees(_user_root())
        worker_ok = False
        try:
            url = f"{config.worker.worker_url.rstrip('/')}/health"
            if worker_http_client is not None:
                resp = worker_http_client.get(url, timeout=1.5)
            else:
                resp = httpx.get(url, timeout=1.5)
            worker_ok = resp.status_code == 200
        except Exception:
            worker_ok = False

        return {
            "project_root": str(svc.paths.root),
            "active_project_id": current_project_id.get() or active_id,
            "projects": projects,
            "hosted_mode": is_hosted,
            "auth_enabled": auth_enabled,
            "multi_user": is_multi_user,
            "current_user": current_username.get(),
            "audio_bible": bible.model_dump(mode="json"),
            "config": config.model_dump(mode="json"),
            "budget": budget.model_dump(mode="json"),
            "worker_connected": worker_ok,
            "presets": {
                k: {
                    "preset_id": p.preset_id,
                    "role": p.role,
                    "channels": p.channels,
                    "sample_rate": p.sample_rate,
                    "format": p.format,
                    "description": p.description,
                }
                for k, p in BUILTIN_PRESETS.items()
            },
            "sfx_providers": [
                {
                    "key": "stable_audio_open_small",
                    "label": "Stable Audio Open Small (빠른 AI SFX · 최대 11초 · 상업 안전)",
                    "commercial_cleared": True,
                },
                {
                    "key": "stable_audio_open_1_0",
                    "label": "Stable Audio Open 1.0 (고품질 SFX·환경음 · 최대 47초 · 상업 안전)",
                    "commercial_cleared": True,
                },
            ],
            "bgm_providers": [
                {
                    "key": "ace_step_1_5",
                    "label": "ACE-Step 1.5 XL-SFT (최고품질 AI BGM · MIT 상업 안전)",
                    "commercial_cleared": True,
                },
            ],
            "worker_models": sorted(WORKER_MODEL_CATALOG.keys()),
            "preferences": svc.get_preferences().model_dump(mode="json"),
            "game_profile": (
                svc.get_game_profile().model_dump(mode="json")
                if svc.get_game_profile() is not None
                else None
            ),
            "game_docs": svc.list_game_docs(),
            "feedback_tags": SoundForgeService.get_feedback_tags(),
            "reference_anchors": [a.model_dump(mode="json") for a in svc.list_reference_anchors()],
            "preference_models": [m.model_dump(mode="json") for m in svc.list_preference_models()],
            "pending_sync_count": svc.store.count_pending_sync_events(),
            "total_sync_count": svc.store.count_total_sync_events(),
            "tree": tree,
            "jobs": [j.model_dump(mode="json") for j in svc.list_jobs(limit=15)],
        }

    @web_app.put("/api/bible")
    def update_bible(req: UpdateBibleRequest) -> dict[str, Any]:
        try:
            bible = _svc().update_audio_bible(
                genre=req.genre,
                tone_keywords=req.tone_keywords,
                materials_and_instruments=req.materials_and_instruments,
                attack_and_reverb_notes=req.attack_and_reverb_notes,
                forbidden_elements=req.forbidden_elements,
                default_output_dir=req.default_output_dir,
                default_preset=req.default_preset,
            )
            return bible.model_dump(mode="json")
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.post("/api/smart-estimate")
    def smart_estimate(req: SmartEstimateRequest) -> dict[str, Any]:
        # Dry-run quote screen: when the user explicitly selects Best-of-N (>1x) in Web UI,
        # allow generating the quote preview so they can review total calls/cost before confirming.
        allow_os = (
            req.allow_paid_oversample
            if req.allow_paid_oversample is not None
            else bool(req.oversample_factor and req.oversample_factor > 1)
        )
        try:
            return _svc().smart_estimate(
                prompt=req.prompt,
                count=req.count,
                duration_sec=req.duration_sec,
                modality_override=req.modality_override,
                provider_override=req.provider_override,
                preset_id=req.preset_id,
                set_slug=req.set_slug,
                bpm=req.bpm,
                loop_crossfade_ms=req.loop_crossfade_ms,
                oversample_factor=req.oversample_factor,
                allow_paid_oversample=allow_os,
                quality_mode=req.quality_mode,
                reference_version_id=req.reference_version_id,
                use_pinned_anchor=req.use_pinned_anchor,
                http_client=worker_http_client,
            )
        except (
            PromptGuardrailError,
            CommercialPolicyError,
            KeyError,
            ValueError,
            RuntimeError,
        ) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.post("/api/batch-estimate")
    def batch_estimate(req: BatchEstimateRequest) -> dict[str, Any]:
        svc = _svc()
        # Pre-translate all Korean batch prompts in a single Gemini JSON request
        # so each subsequent smart_estimate() hits memory/disk cache with 0 extra LLM calls.
        pre_batch_inputs = [
            (
                item.prompt.strip(),
                item.modality_override or infer_modality_from_prompt(item.prompt.strip()),
                item.modality_override,
            )
            for item in req.items
            if item.prompt.strip()
        ]
        if len(pre_batch_inputs) >= 2:
            try:
                translate_sound_prompts_batch(pre_batch_inputs)
            except Exception:
                pass

        results: list[dict[str, Any]] = []
        valid_count = 0
        total_candidates = 0
        total_cost = Decimal("0")

        for idx, item in enumerate(req.items):
            prompt_clean = item.prompt.strip()
            if not prompt_clean:
                results.append(
                    {
                        "index": idx,
                        "prompt": item.prompt,
                        "count": item.count,
                        "ok": False,
                        "estimate": None,
                        "error": "프롬프트가 비어 있습니다.",
                    }
                )
                continue
            try:
                est = svc.smart_estimate(
                    prompt=prompt_clean,
                    count=item.count,
                    duration_sec=item.duration_sec,
                    modality_override=item.modality_override,
                    http_client=worker_http_client,
                )
                valid_count += 1
                total_candidates += int(est.get("candidate_count") or item.count)
                try:
                    total_cost += Decimal(str(est.get("estimated_max_usd") or "0"))
                except Exception:
                    pass
                results.append(
                    {
                        "index": idx,
                        "prompt": prompt_clean,
                        "count": item.count,
                        "ok": True,
                        "estimate": est,
                        "error": None,
                    }
                )
            except (
                PromptGuardrailError,
                CommercialPolicyError,
                BudgetExceededError,
                KeyError,
                ValueError,
                RuntimeError,
            ) as exc:
                results.append(
                    {
                        "index": idx,
                        "prompt": prompt_clean,
                        "count": item.count,
                        "ok": False,
                        "estimate": None,
                        "error": str(exc),
                    }
                )

        return {
            "items": results,
            "valid_count": valid_count,
            "total_candidates": total_candidates,
            "total_estimated_cost_usd": str(total_cost.quantize(Decimal("0.0001"))),
        }

    @web_app.post("/api/sfx/estimate")
    def estimate_sfx(req: EstimateSfxRequest) -> dict[str, Any]:
        try:
            return _svc().estimate_sfx(
                prompt=req.prompt,
                set_slug=req.set_slug,
                count=req.count,
                duration_sec=req.duration_sec,
                preset_id=req.preset_id,
                provider_override=req.provider_override,
                export_subdir=req.export_subdir,
                oversample_factor=req.oversample_factor,
                allow_paid_oversample=req.allow_paid_oversample,
                http_client=worker_http_client,
            )
        except (
            PromptGuardrailError,
            CommercialPolicyError,
            KeyError,
            ValueError,
            RuntimeError,
        ) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.post("/api/sfx/generate")
    def generate_sfx(req: ExecuteSfxRequest) -> dict[str, Any]:
        try:
            job = _svc().generate_sfx(
                quote_id=req.quote_id,
                request_key=req.request_key,
                seed_base=req.seed_base,
                http_client=worker_http_client,
            )
            return job.model_dump(mode="json")
        except (
            BudgetExceededError,
            IdempotencyConflictError,
            CommercialPolicyError,
            KeyError,
            ValueError,
        ) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @web_app.post("/api/bgm/estimate")
    def estimate_bgm(req: EstimateBgmRequest) -> dict[str, Any]:
        try:
            return _svc().estimate_bgm(
                prompt=req.prompt,
                set_slug=req.set_slug,
                count=req.count,
                duration_sec=req.duration_sec,
                bpm=req.bpm,
                instrumental=req.instrumental,
                loop_crossfade_ms=req.loop_crossfade_ms,
                preset_id=req.preset_id,
                provider_override=req.provider_override,
                export_subdir=req.export_subdir,
                quality_mode=req.quality_mode,
                oversample_factor=req.oversample_factor,
                allow_paid_oversample=req.allow_paid_oversample,
                task_type=req.task_type,
                reference_version_id=req.reference_version_id,
                use_pinned_anchor=req.use_pinned_anchor,
                source_version_id=req.source_version_id,
                audio_cover_strength=req.audio_cover_strength,
                repainting_start_sec=req.repainting_start_sec,
                repainting_end_sec=req.repainting_end_sec,
                http_client=worker_http_client,
            )
        except (
            PromptGuardrailError,
            CommercialPolicyError,
            KeyError,
            ValueError,
            RuntimeError,
        ) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.post("/api/bgm/generate")
    def generate_bgm(req: ExecuteSfxRequest) -> dict[str, Any]:
        try:
            job = _svc().generate_bgm(
                quote_id=req.quote_id,
                request_key=req.request_key,
                seed_base=req.seed_base,
                http_client=worker_http_client,
            )
            return job.model_dump(mode="json")
        except (
            BudgetExceededError,
            IdempotencyConflictError,
            CommercialPolicyError,
            KeyError,
            ValueError,
        ) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @web_app.post("/api/jobs/sfx/start")
    def start_sfx_job_async(req: ExecuteSfxRequest) -> dict[str, Any]:
        svc = _svc()
        try:
            svc.store.get_quote(req.quote_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        proj_dir = current_project_root.get() or project_root
        owner = current_username.get()
        return _start_async_task(
            kind="sfx",
            initial_stage="AI SFX 생성 준비 중...",
            project_dir=proj_dir,
            owner_user=owner,
            runner=lambda bg_svc, cb: bg_svc.generate_sfx(
                quote_id=req.quote_id,
                request_key=req.request_key,
                seed_base=req.seed_base,
                http_client=worker_http_client,
                progress_callback=cb,
            ),
        )

    @web_app.post("/api/jobs/bgm/start")
    def start_bgm_job_async(req: ExecuteSfxRequest) -> dict[str, Any]:
        svc = _svc()
        try:
            svc.store.get_quote(req.quote_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        proj_dir = current_project_root.get() or project_root
        owner = current_username.get()
        return _start_async_task(
            kind="bgm",
            initial_stage="GPU 워커 준비 및 ACE-Step 1.5 모델 초기화 중...",
            project_dir=proj_dir,
            owner_user=owner,
            runner=lambda bg_svc, cb: bg_svc.generate_bgm(
                quote_id=req.quote_id,
                request_key=req.request_key,
                seed_base=req.seed_base,
                http_client=worker_http_client,
                progress_callback=cb,
            ),
        )

    @web_app.post("/api/versions/{version_id:path}/remaster")
    def start_remaster_version_async(
        version_id: str, req: RemasterVersionRequest
    ) -> dict[str, Any]:
        svc = _svc()
        try:
            svc.store.get_version(version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        proj_dir = current_project_root.get() or project_root
        owner = current_username.get()
        return _start_async_task(
            kind="remaster",
            initial_stage="XL-SFT 최고품질 리마스터링 준비 중...",
            project_dir=proj_dir,
            owner_user=owner,
            runner=lambda bg_svc, cb: bg_svc.remaster_bgm_version(
                version_id,
                quality_mode=req.quality_mode,
                audio_cover_strength=req.audio_cover_strength,
                prompt_override=req.prompt_override,
                http_client=worker_http_client,
                progress_callback=cb,
            ),
        )

    @web_app.post("/api/versions/{version_id:path}/repaint")
    def start_repaint_version_async(
        version_id: str, req: RepaintVersionRequest
    ) -> dict[str, Any]:
        if req.end_sec <= req.start_sec or (req.end_sec - req.start_sec) < 0.5:
            raise HTTPException(
                status_code=400,
                detail="리페인트 구간은 최소 0.5초 이상이어야 합니다.",
            )
        svc = _svc()
        try:
            svc.store.get_version(version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        proj_dir = current_project_root.get() or project_root
        owner = current_username.get()
        return _start_async_task(
            kind="repaint",
            initial_stage=(
                f"{req.start_sec:.1f}s~{req.end_sec:.1f}s 선택 구간 리페인트 준비 중..."
            ),
            project_dir=proj_dir,
            owner_user=owner,
            runner=lambda bg_svc, cb: bg_svc.repaint_bgm_section(
                version_id,
                start_sec=req.start_sec,
                end_sec=req.end_sec,
                prompt_override=req.prompt_override,
                quality_mode=req.quality_mode,
                http_client=worker_http_client,
                progress_callback=cb,
            ),
        )

    @web_app.get("/api/jobs/tasks/{task_id}")
    def get_async_task_status(task_id: str) -> dict[str, Any]:
        owner = current_username.get()
        with _async_lock:
            entry = _async_tasks.get(task_id)
            if entry is None:
                raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
            if is_multi_user and entry.get("owner_user") != owner:
                raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
            return {
                "task_id": entry["task_id"],
                "kind": entry["kind"],
                "status": entry["status"],
                "stage_ko": entry["stage_ko"],
                "done": entry["done"],
                "total": entry["total"],
                "job": entry["job"],
                "error": entry["error"],
            }

    @web_app.put("/api/worker-config")
    def update_worker_config(req: UpdateWorkerConfigRequest) -> dict[str, Any]:
        try:
            cfg = _svc().update_worker_config(
                mode=req.mode,
                worker_url=req.worker_url,
                sfx_provider=req.sfx_provider,
                bgm_provider=req.bgm_provider,
            )
            return cfg.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.post("/api/ingest")
    async def ingest_upload(
        file: UploadFile = File(...),
        set_slug: str = Form(...),
        asset_slug: str = Form(...),
        preset_id: str | None = Form(None),
    ) -> dict[str, Any]:
        suffix = Path(file.filename or "upload.wav").suffix or ".wav"
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            with tempfile.TemporaryDirectory(prefix="sf_upload_") as td:
                tmp_file = Path(td) / f"upload{suffix}"
                tmp_file.write_bytes(data)
                orig_stem = Path(file.filename or "").stem.strip()
                ver, qa = _svc().ingest_audio(
                    tmp_file,
                    set_slug=set_slug,
                    asset_slug=asset_slug,
                    display_name=orig_stem or asset_slug,
                    preset_id=preset_id or None,
                )
            return {
                "version": ver.model_dump(mode="json"),
                "qa": qa.model_dump(mode="json"),
            }
        except (ValueError, KeyError, CommercialPolicyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.get("/api/versions/{version_id:path}/audio")
    def stream_version_audio(version_id: str, request: Request) -> Response:
        svc = _svc()
        try:
            ver = svc.store.get_version(version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        etag = f'"{ver.sha256}"'
        cache_headers = {
            "ETag": etag,
            "Cache-Control": "private, max-age=86400, immutable",
        }
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=cache_headers)
        audio_path = (svc.paths.agent_dir / ver.rel_path).resolve()
        if not audio_path.is_file():
            raise HTTPException(status_code=404, detail="Audio file missing in workspace.")
        media = "audio/wav" if audio_path.suffix.lower() == ".wav" else "application/octet-stream"
        if audio_path.suffix.lower() == ".ogg":
            media = "audio/ogg"
        elif audio_path.suffix.lower() == ".mp3":
            media = "audio/mpeg"
        return FileResponse(
            audio_path,
            media_type=media,
            filename=audio_path.name,
            headers=cache_headers,
        )

    @web_app.get("/api/versions/{version_id:path}/download")
    def download_version_audio(version_id: str) -> FileResponse:
        svc = _svc()
        try:
            ver = svc.store.get_version(version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        audio_path = (svc.paths.agent_dir / ver.rel_path).resolve()
        if not audio_path.is_file():
            raise HTTPException(status_code=404, detail="Audio file missing in workspace.")
        media = "audio/wav" if audio_path.suffix.lower() == ".wav" else "application/octet-stream"
        if audio_path.suffix.lower() == ".ogg":
            media = "audio/ogg"
        elif audio_path.suffix.lower() == ".mp3":
            media = "audio/mpeg"
        safe_name = f"{ver.id.replace('@', '_')}{audio_path.suffix.lower()}"
        return FileResponse(
            audio_path,
            media_type=media,
            filename=safe_name,
            content_disposition_type="attachment",
        )

    @web_app.get("/api/versions/{version_id:path}/waveform")
    def get_waveform(version_id: str, request: Request, buckets: int = 360) -> Response:
        svc = _svc()
        try:
            ver = svc.store.get_version(version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        etag = f'"wf-{ver.sha256}-{buckets}"'
        cache_headers = {
            "ETag": etag,
            "Cache-Control": "private, max-age=86400, immutable",
        }
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=cache_headers)
        audio_path = (svc.paths.agent_dir / ver.rel_path).resolve()
        if not audio_path.is_file():
            raise HTTPException(status_code=404, detail="Audio file missing in workspace.")
        data = _compute_waveform_peaks(audio_path, buckets=buckets)
        return JSONResponse(content=data, headers=cache_headers)

    @web_app.get("/api/versions/{version_id:path}/spectrogram")
    def get_spectrogram(version_id: str) -> FileResponse:
        try:
            res = _svc().render_spectrogram(version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return FileResponse(res["spectrogram_path"], media_type="image/png")

    @web_app.post("/api/versions/{version_id:path}/process")
    def process_version(version_id: str, req: ProcessVersionRequest) -> dict[str, Any]:
        try:
            ver, qa = _svc().process_audio(
                version_id,
                ProcessOptions(
                    start_ms=req.start_ms,
                    end_ms=req.end_ms,
                    fade_in_ms=req.fade_in_ms,
                    fade_out_ms=req.fade_out_ms,
                    gain_db=req.gain_db,
                    attenuate_peak_to_preset=req.attenuate_peak_to_preset,
                    loop_crossfade_ms=req.loop_crossfade_ms,
                    target_lufs=req.target_lufs,
                    use_loudnorm=req.use_loudnorm,
                    true_peak_limit_dbtp=req.true_peak_limit_dbtp,
                    highpass_hz=req.highpass_hz,
                    mono_below_hz=req.mono_below_hz,
                    lowpass_hz=req.lowpass_hz,
                    eq_low_db=req.eq_low_db,
                    eq_mid_db=req.eq_mid_db,
                    eq_high_db=req.eq_high_db,
                    eq_low_hz=req.eq_low_hz,
                    eq_mid_hz=req.eq_mid_hz,
                    eq_high_hz=req.eq_high_hz,
                    comp_threshold_db=req.comp_threshold_db,
                    comp_ratio=req.comp_ratio,
                    comp_attack_ms=req.comp_attack_ms,
                    comp_release_ms=req.comp_release_ms,
                    comp_makeup_db=req.comp_makeup_db,
                    deharsh_amount=req.deharsh_amount,
                    room_size=req.room_size,
                    room_mix=req.room_mix,
                    preset_id=req.preset_id,
                ),
            )
            return {
                "version": ver.model_dump(mode="json"),
                "qa": qa.model_dump(mode="json"),
            }
        except (KeyError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.post("/api/versions/{version_id:path}/review")
    def review_version(version_id: str, req: ReviewVersionRequest) -> dict[str, Any]:
        try:
            svc = _svc()
            ver, qa, learning = svc.review_version_with_learning(
                version_id,
                approve=req.approve,
                note=req.note,
                tags=req.tags,
            )
            return {
                "version": ver.model_dump(mode="json"),
                "qa": qa.model_dump(mode="json") if qa else None,
                "learning": learning,
                "preferences": svc.get_preferences().model_dump(mode="json"),
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.patch("/api/versions/{version_id:path}")
    def rename_version(version_id: str, req: RenameDisplayNameRequest) -> dict[str, Any]:
        try:
            return {"version": _svc().rename_version(version_id, req.display_name)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.delete("/api/versions/{version_id:path}")
    def delete_version(version_id: str) -> dict[str, Any]:
        try:
            return _svc().delete_version(version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @web_app.patch("/api/sets/{set_slug:path}")
    def rename_set(set_slug: str, req: RenameDisplayNameRequest) -> dict[str, Any]:
        try:
            return {"set": _svc().rename_set(set_slug, req.display_name)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.delete("/api/sets/{set_slug:path}")
    def delete_set(set_slug: str) -> dict[str, Any]:
        try:
            return _svc().delete_set(set_slug)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @web_app.delete("/api/cleanup/rejected")
    def cleanup_rejected() -> dict[str, Any]:
        return _svc().cleanup_rejected_versions()

    @web_app.get("/api/export/bundle.zip")
    def download_approved_bundle() -> Response:
        svc = _svc()
        zip_bytes, approved_count, _paths = svc.build_approved_zip_bundle()
        if approved_count == 0:
            raise HTTPException(
                status_code=400,
                detail="승인된 오디오 버전이 없습니다. 먼저 원하는 버전을 '승인'해주세요.",
            )
        bible = svc.get_audio_bible()
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", bible.project_name.strip().lower()).strip("_")
        fname = f"{safe_slug or 'cuecraft'}_approved_audio.zip"
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{fname}"',
                "X-SoundForge-Approved-Count": str(approved_count),
            },
        )

    @web_app.get("/api/preferences")
    def get_preferences() -> dict[str, Any]:
        svc = _svc()
        return {
            "preferences": svc.get_preferences().model_dump(mode="json"),
            "feedback_tags": SoundForgeService.get_feedback_tags(),
            "hub": svc.get_config().hub.model_dump(mode="json"),
            "pending_sync_count": svc.store.count_pending_sync_events(),
            "total_sync_count": svc.store.count_total_sync_events(),
        }

    @web_app.put("/api/preferences/enabled")
    def set_preferences_enabled(req: SetPreferencesEnabledRequest) -> dict[str, Any]:
        return _svc().set_preferences_enabled(req.enabled).model_dump(mode="json")

    @web_app.patch("/api/preferences/rules/{rule_id:path}")
    def update_preference_rule(rule_id: str, req: UpdatePreferenceRuleRequest) -> dict[str, Any]:
        svc = _svc()
        prof = svc.get_preferences()
        if req.enabled is not None:
            prof = svc.toggle_preference_rule(rule_id, enabled=req.enabled)
        if req.pinned is not None:
            prof = svc.pin_preference_rule(rule_id, pinned=req.pinned)
        return prof.model_dump(mode="json")

    @web_app.post("/api/preferences/reset")
    def reset_preferences(req: ResetPreferencesRequest) -> dict[str, Any]:
        return _svc().reset_preferences(clear_history=req.clear_history).model_dump(mode="json")

    @web_app.post("/api/preferences/promote")
    def promote_preference_rule(req: PromotePreferenceRuleRequest) -> dict[str, Any]:
        try:
            return _svc().promote_preference_rule_to_bible(req.rule_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @web_app.put("/api/hub-config")
    def update_hub_config(req: UpdateHubConfigRequest) -> dict[str, Any]:
        try:
            cfg = _svc().update_hub_config(
                enabled=req.enabled,
                hub_url=req.hub_url,
                share_anonymous_signals=req.share_anonymous_signals,
                share_generated_audio_for_training=req.share_generated_audio_for_training,
                auto_sync=req.auto_sync,
            )
            return cfg.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.post("/api/hub/sync")
    def sync_hub() -> dict[str, Any]:
        return _svc().sync_hub(http_client=worker_http_client)

    @web_app.get("/api/profile/docs")
    def list_profile_docs() -> dict[str, Any]:
        return {"docs": _svc().list_game_docs()}

    @web_app.post("/api/profile/docs")
    async def upload_profile_doc(file: UploadFile = File(...)) -> dict[str, Any]:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="비어 있는 파일입니다.")
        try:
            svc = _svc()
            doc = svc.upload_game_doc(file.filename or "game_design.txt", data)
            return {"doc": doc, "docs": svc.list_game_docs()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.delete("/api/profile/docs/{doc_id:path}")
    def delete_profile_doc(doc_id: str) -> dict[str, Any]:
        svc = _svc()
        removed = svc.delete_game_doc(doc_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"doc_id": doc_id, "deleted": True, "docs": svc.list_game_docs()}

    @web_app.post("/api/profile/analyze")
    def analyze_profile(req: AnalyzeProfileRequest) -> dict[str, Any]:
        prof = _svc().analyze_game_profile(
            user_description=req.user_description,
            apply_to_bible=req.apply_to_bible,
        )
        return prof.model_dump(mode="json")

    @web_app.put("/api/profile")
    def update_profile(req: UpdateGameProfileRequest) -> dict[str, Any]:
        prof = _svc().update_game_profile(
            primary_genre=req.primary_genre,
            sub_genres=req.sub_genres,
            setting_era=req.setting_era,
            art_style=req.art_style,
            target_platform=req.target_platform,
            confirmed_by_user=req.confirmed_by_user,
        )
        return prof.model_dump(mode="json")

    @web_app.post("/api/recommend")
    def recommend_plan(req: RecommendPlanRequest) -> dict[str, Any]:
        rec = _svc().recommend_sound_plan(
            scene_or_prompt=req.scene_or_prompt,
            modality=req.modality,
            allow_cc_by=req.allow_cc_by,
        )
        return rec.model_dump(mode="json")

    @web_app.get("/api/anchors")
    def list_anchors() -> dict[str, Any]:
        svc = _svc()
        return {
            "anchors": [a.model_dump(mode="json") for a in svc.list_reference_anchors()],
            "preference_models": [m.model_dump(mode="json") for m in svc.list_preference_models()],
        }

    @web_app.post("/api/anchors")
    def pin_anchor(req: PinAnchorRequest) -> dict[str, Any]:
        try:
            return (
                _svc().add_reference_anchor(req.version_id, note=req.note).model_dump(mode="json")
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @web_app.delete("/api/anchors/{version_id:path}")
    def unpin_anchor(version_id: str) -> dict[str, Any]:
        return {"version_id": version_id, "removed": _svc().remove_reference_anchor(version_id)}

    @web_app.get("/api/preferences/export-telemetry")
    def export_telemetry(include_synced: bool = True) -> Response:
        bundle = _svc().export_telemetry_bundle(include_synced=include_synced)
        short_id = str(bundle.get("install_hash") or "anon")[:8]
        filename = f"soundforge_telemetry_{short_id}.json"
        content = json.dumps(bundle, ensure_ascii=False, indent=2) + "\n"
        return Response(
            content=content,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @web_app.post("/api/preferences/import-priors")
    async def import_priors_upload(file: UploadFile = File(...)) -> dict[str, Any]:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            with tempfile.TemporaryDirectory(prefix="sf_priors_") as td:
                tmp_file = Path(td) / "priors_latest.json"
                tmp_file.write_bytes(data)
                return _svc().import_global_priors(tmp_file)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @web_app.get("/api/preferences/export-dpo")
    def export_dpo_dataset(
        modality: Literal["sfx", "bgm", "ambience"] | None = None,
        include_implicit: bool = True,
    ) -> PlainTextResponse:
        res = _svc().export_preference_dataset(modality=modality, include_implicit=include_implicit)
        return PlainTextResponse(res["content"] or "", media_type="application/x-ndjson")

    @web_app.post("/api/versions/{version_id:path}/export")
    def export_version(version_id: str, req: ExportVersionRequest) -> dict[str, Any]:
        try:
            rec = _svc().export_asset(
                version_id,
                target_rel_path=req.target_rel_path,
                preset_id=req.preset_id,
                force=req.force,
            )
            return rec.model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ExportError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @web_app.get("/api/compliance")
    def compliance(fmt: Literal["md", "json"] = "md") -> PlainTextResponse:
        content = _svc().export_compliance_report(fmt=fmt)
        media = "application/json" if fmt == "json" else "text/markdown; charset=utf-8"
        return PlainTextResponse(content, media_type=media)

    return web_app
