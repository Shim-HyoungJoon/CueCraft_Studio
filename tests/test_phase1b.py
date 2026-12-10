"""Phase 1B acceptance tests: Worker HTTP, budget reservation, partial timeout, Web Studio, MCP."""

from __future__ import annotations

import ast
import asyncio
import io
import json
import uuid
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from soundforge.core.generation import PromptGuardrailError
from soundforge.core.models import ProcessOptions
from soundforge.core.project import load_project_config, save_project_config
from soundforge.core.qa import sha256_file
from soundforge.core.service import SoundForgeService
from soundforge.core.storage import BudgetExceededError, IdempotencyConflictError
from soundforge.mcp_server.server import create_mcp_server
from soundforge.providers.base import (
    BaseAudioProvider,
    CommercialPolicyError,
    GeneratedAudioArtifact,
    ProviderCapabilities,
    ProviderTimeoutUnknownError,
    QuoteResult,
)
from soundforge.web.server import create_web_app
from soundforge.worker.engines import EngineOutput
from soundforge.worker.server import create_worker_app


class _MockStableAudioEngine:
    """Fast deterministic mock for `stabilityai/stable-audio-open-small` in HTTP worker tests."""

    def generate(
        self,
        *,
        prompt: str,
        duration_sec: float = 1.5,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> EngineOutput:
        eff_seed = 42 if seed is None else int(seed)
        sr = 44100
        n = max(1, int(sr * max(0.3, min(duration_sec, 11.0))))
        t = np.arange(n, dtype=np.float64) / sr
        freq = 380.0 + (eff_seed % 11) * 45.0
        sig_l = 0.55 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * 4.0)
        sig_r = 0.55 * np.sin(2.0 * np.pi * (freq * 1.02) * t) * np.exp(-t * 4.2)
        buf = io.BytesIO()
        sf.write(buf, np.column_stack([sig_l, sig_r]), sr, format="WAV", subtype="PCM_16")
        return EngineOutput(
            wav_bytes=buf.getvalue(),
            sample_rate=sr,
            channels=2,
            duration_ms=int(round(n / sr * 1000)),
            seed=eff_seed,
            model_id="stabilityai/stable-audio-open-small",
            license_id="stability-community-1m",
        )


def _make_worker_http_client() -> httpx.Client:
    """Create an in-process HTTP client talking directly to the real FastAPI worker app."""
    worker_app = create_worker_app(sfx_engine=_MockStableAudioEngine())
    # FastAPI TestClient inherits from httpx.Client and talks to ASGI directly
    return TestClient(worker_app, base_url="http://127.0.0.1:8100")


def _tiny_valid_wav_bytes(freq_hz: float = 480.0, duration_sec: float = 0.4) -> bytes:
    sr = 48000
    t = np.arange(int(sr * duration_sec), dtype=np.float64) / sr
    wave = 0.7 * np.sin(2.0 * np.pi * freq_hz * t) * np.exp(-t * 5.0)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _PartialTimeoutPaidProvider(BaseAudioProvider):
    """Test provider where candidates 1 & 2 succeed and candidate 3 times out (unknown_billing)."""

    def __init__(self, cost_per_call: float = 0.10, fail_on_call: int | None = 3) -> None:
        self.cost_per_call = cost_per_call
        self.fail_on_call = fail_on_call
        self.calls = 0

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_id="mock_paid_api",
            model_id="mock/commercial-sfx-v1",
            modalities=("sfx",),
            max_duration_sec=10.0,
            supports_batch=False,
            supports_reference=False,
            default_output_codec="wav",
            license_id="mock-commercial-paid",
            commercial_cleared=True,
            terms_url="https://example.com/terms",
            is_paid_api=True,
        )

    def estimate(self, *, duration_sec: float, count: int) -> QuoteResult:
        return QuoteResult(
            quote_id=f"qt_{uuid.uuid4().hex[:10]}",
            provider_id=self.capabilities.provider_id,
            model_id=self.capabilities.model_id,
            candidate_count=count,
            max_calls=count,
            estimated_max_usd=round(self.cost_per_call * count, 6),
        )

    def generate_sfx(
        self,
        *,
        prompt: str,
        duration_sec: float,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> GeneratedAudioArtifact:
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise ProviderTimeoutUnknownError("Read timed out after dispatch")
        return GeneratedAudioArtifact(
            audio_bytes=_tiny_valid_wav_bytes(freq_hz=400.0 + self.calls * 70.0),
            codec_ext=".wav",
            mime_type="audio/wav",
            seed=seed,
            actual_cost_usd=self.cost_per_call,
        )


def test_1_worker_http_sfx_batch_trim_and_unity_meta_e2e(tmp_path: Path) -> None:
    project_root = tmp_path / "UnityCombat"
    SoundForgeService.init_project(project_root, genre="Dark Fantasy RPG")
    svc = SoundForgeService.open(project_root)

    with _make_worker_http_client() as worker_client:
        # Step 1: Estimate (dry-run, zero generation)
        quote = svc.estimate_sfx(
            prompt="iron sword metallic clash, sharp attack, short tail",
            set_slug="sword_hit",
            count=3,
            duration_sec=1.0,
            preset_id="unity_3d_sfx",
            provider_override="stable_audio_open_small",
            export_subdir="SFX/Combat",
            http_client=worker_client,
        )
        assert quote["candidate_count"] == 3
        assert quote["estimated_max_usd"] == 0.0
        assert quote["commercial_cleared"] is True
        assert quote["license_id"] == "stability-community-1m"

        # Step 2: Execute approved quote
        job = svc.generate_sfx(
            quote_id=quote["quote_id"],
            request_key="req-combat-set-1",
            seed_base=100,
            http_client=worker_client,
        )
        assert job.status == "succeeded"
        assert job.result["succeeded_count"] == 3
        cands = job.result["candidates"]
        assert len(cands) == 3

        # Raw stereo 44.1kHz preserved as v1, Unity Mono 48kHz derived automatically as v2
        for c in cands:
            assert c["raw_version_id"].endswith("@v1")
            assert c["derived_version_id"].endswith("@v2")
            assert c["qa_verdict"] == "pass"

        # Step 3: Trim ONLY #2 tail -> v3 (leaves #1 and #3 completely untouched)
        v2_02 = cands[1]["derived_version_id"]
        v3_02, qa_v3 = svc.process_audio(
            v2_02,
            ProcessOptions(end_ms=350.0, fade_out_ms=25.0, preset_id="unity_3d_sfx"),
        )
        assert v3_02.id == "sword_hit_02@v3"
        assert v3_02.review_status == "unreviewed"
        assert qa_v3.verdict == "pass"

        # Step 4: Approve #1@v2, #2@v3, #3@v2 and export to Unity Combat folder
        chosen = [cands[0]["derived_version_id"], v3_02.id, cands[2]["derived_version_id"]]
        for vid in chosen:
            svc.review_version(vid, approve=True)
            svc.export_asset(vid)

        combat_dir = project_root / "Assets" / "Audio" / "SFX" / "Combat"
        assert (combat_dir / "sword_hit_01.wav").is_file()
        assert (combat_dir / "sword_hit_02.wav").is_file()
        assert (combat_dir / "sword_hit_03.wav").is_file()


def test_2_idempotency_budget_guard_and_partial_timeout_unknown_billing(tmp_path: Path) -> None:
    project_root = tmp_path / "BudgetGame"
    SoundForgeService.init_project(project_root)
    svc = SoundForgeService.open(project_root)

    # Set tight daily budget ($0.35) and session limit ($0.35)
    cfg = load_project_config(svc.paths)
    cfg.budget.daily_limit_usd = 0.35
    cfg.budget.session_limit_usd = 0.35
    save_project_config(svc.paths, cfg)

    provider = _PartialTimeoutPaidProvider(cost_per_call=0.10, fail_on_call=3)

    # 3 candidates * $0.10 = $0.30 (within $0.35)
    quote = svc.estimate_sfx(
        prompt="heavy shield block",
        set_slug="shield_hit",
        count=3,
        duration_sec=1.0,
        provider_instance=provider,
    )
    job = svc.generate_sfx(
        quote_id=quote["quote_id"],
        request_key="req-shield-001",
        provider_instance=provider,
    )

    # 2 succeeded immediately playable, 1 isolated as unknown_billing with $0.10 still reserved!
    assert job.status == "unknown_billing"
    assert job.result["succeeded_count"] == 2
    assert job.result["unknown_billing_count"] == 1
    assert job.actual_usd == pytest.approx(0.20, abs=1e-5)
    assert job.reserved_usd == pytest.approx(0.10, abs=1e-5)

    # Idempotent replay with same request_key returns existing job without calling provider again
    calls_before = provider.calls
    replayed = svc.generate_sfx(
        quote_id=quote["quote_id"],
        request_key="req-shield-001",
        provider_instance=provider,
    )
    assert replayed.id == job.id
    assert provider.calls == calls_before

    # Reusing same request_key with DIFFERENT quote/payload raises IdempotencyConflictError
    quote2 = svc.estimate_sfx(
        prompt="different sound",
        set_slug="other_hit",
        count=1,
        duration_sec=1.0,
        provider_instance=provider,
    )
    with pytest.raises(IdempotencyConflictError):
        svc.generate_sfx(
            quote_id=quote2["quote_id"],
            request_key="req-shield-001",
            provider_instance=provider,
        )

    # Remaining daily budget is $0.35 - $0.20(actual) - $0.10(unknown reserved) = $0.05!
    # So a new $0.10 request MUST be blocked by BudgetExceededError!
    summary = svc.get_budget_summary()
    assert summary.spent_today_usd == pytest.approx(0.20, abs=1e-5)
    assert summary.reserved_pending_usd == pytest.approx(0.10, abs=1e-5)
    assert summary.remaining_daily_usd == pytest.approx(0.05, abs=1e-5)

    with pytest.raises(BudgetExceededError):
        svc.generate_sfx(
            quote_id=quote2["quote_id"],
            request_key="req-over-budget",
            provider_instance=provider,
        )


class _NonCommercialProvider(BaseAudioProvider):
    """Non-commercial model stub used to verify CommercialPolicyGuard blocks it."""

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_id="blocked_demo",
            model_id="facebook/audiogen-medium",
            modalities=("sfx",),
            max_duration_sec=10.0,
            supports_batch=False,
            supports_reference=False,
            default_output_codec="wav",
            license_id="CC-BY-NC-4.0",
            commercial_cleared=False,
            terms_url="https://example.com/nc",
        )

    def estimate(self, *, duration_sec: float, count: int) -> QuoteResult:
        return QuoteResult(
            quote_id="qt_nc",
            provider_id=self.capabilities.provider_id,
            model_id=self.capabilities.model_id,
            candidate_count=count,
            max_calls=count,
            estimated_max_usd=0.0,
        )

    def generate_sfx(
        self,
        *,
        prompt: str,
        duration_sec: float,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> GeneratedAudioArtifact:
        raise AssertionError("Non-commercial provider should never be invoked")


def test_3_prompt_guardrail_and_non_commercial_model_blocked(tmp_path: Path) -> None:
    project_root = tmp_path / "GuardProj"
    SoundForgeService.init_project(project_root, commercial_only=True)
    svc = SoundForgeService.open(project_root)
    svc.update_audio_bible(forbidden_elements=["elden ring", "hans zimmer"])

    with pytest.raises(PromptGuardrailError):
        svc.estimate_sfx(
            prompt="sword clang like Elden Ring boss",
            provider_override="stable_audio_open_small",
        )

    # Non-commercial model must be blocked under commercial_only=True
    with pytest.raises(CommercialPolicyError):
        svc.estimate_sfx(prompt="metal sword clang", provider_instance=_NonCommercialProvider())


def test_4_web_studio_full_api_and_gui_to_sqlite_sync(tmp_path: Path) -> None:
    project_root = tmp_path / "WebStudioGame"
    SoundForgeService.init_project(project_root, genre="Action RPG")

    with _make_worker_http_client() as worker_client:
        web_app = create_web_app(project_root, worker_http_client=worker_client)
        with TestClient(web_app) as client:
            # 1. HTML Studio UI loads cleanly as CueCraft Studio with collapsible & deletable UI
            r_html = client.get("/")
            assert r_html.status_code == 200
            assert "CueCraft Studio" in r_html.text
            assert "toggleSetCollapse" in r_html.text
            assert "toggleAllSets" in r_html.text
            assert "deleteVersion" in r_html.text
            assert "deleteSet" in r_html.text

            # 2. State endpoint shows worker connected
            r_state = client.get("/api/state")
            assert r_state.status_code == 200
            assert r_state.json()["worker_connected"] is True

            # 3. Estimate & Generate via Web Studio API
            r_est = client.post(
                "/api/sfx/estimate",
                json={
                    "prompt": "sharp metallic sword strike",
                    "set_slug": "web_sword",
                    "count": 2,
                    "duration_sec": 0.9,
                    "preset_id": "unity_3d_sfx",
                    "provider_override": "stable_audio_open_small",
                },
            )
            assert r_est.status_code == 200, r_est.text
            quote_id = r_est.json()["quote_id"]

            r_gen = client.post("/api/sfx/generate", json={"quote_id": quote_id})
            assert r_gen.status_code == 200, r_gen.text
            cand1 = r_gen.json()["result"]["candidates"][0]
            ver_id = cand1["derived_version_id"]

            # 4. Waveform peak data + raw audio streaming work
            r_wave = client.get(f"/api/versions/{ver_id}/waveform")
            assert r_wave.status_code == 200
            assert len(r_wave.json()["peaks"]) > 32

            r_audio = client.get(f"/api/versions/{ver_id}/audio")
            assert r_audio.status_code == 200
            assert r_audio.content[:4] == b"RIFF"

            # 5. Simulate mouse-drag trim in Web UI -> creates v3 immediately visible in core SQLite
            r_proc = client.post(
                f"/api/versions/{ver_id}/process",
                json={
                    "start_ms": 0,
                    "end_ms": 300,
                    "fade_out_ms": 20,
                    "attenuate_peak_to_preset": True,
                    "preset_id": "unity_3d_sfx",
                },
            )
            assert r_proc.status_code == 200, r_proc.text
            v3_id = r_proc.json()["version"]["id"]
            assert v3_id == "web_sword_01@v3"

            # MCP/Core immediately sees the Web GUI edit via shared SQLite ledger
            core_ver = SoundForgeService.open(project_root).store.get_version(v3_id)
            assert core_ver.parent_version_id == ver_id

            # 6. Approve & Export with Unity .meta preservation
            target = project_root / "Assets" / "Audio" / "SFX" / "web_sword_01.wav"
            target.parent.mkdir(parents=True, exist_ok=True)
            meta = Path(f"{target}.meta")
            meta.write_text("guid: web-unity-guid-999\n", encoding="utf-8")
            meta_sha = sha256_file(meta)

            r_rev = client.post(
                f"/api/versions/{v3_id}/review",
                json={"approve": True, "note": "Approved in Web Studio"},
            )
            assert r_rev.status_code == 200

            r_exp = client.post(
                f"/api/versions/{v3_id}/export",
                json={"target_rel_path": "SFX/web_sword_01.wav"},
            )
            assert r_exp.status_code == 200, r_exp.text
            assert r_exp.json()["meta_preserved"] is True
            assert sha256_file(meta) == meta_sha
            assert target.is_file()

            # 7. Compliance report endpoint returns provenance
            r_comp = client.get("/api/compliance?fmt=json")
            assert r_comp.status_code == 200
            comp_data = json.loads(r_comp.text)
            assert comp_data["summary"]["total_exported_assets"] == 1
            assert comp_data["summary"]["all_commercial_cleared"] is True

            # 8. Delete single version (v3) -> removes workspace file but preserves exported target
            r_del_v = client.delete(f"/api/versions/{v3_id}")
            assert r_del_v.status_code == 200, r_del_v.text
            assert r_del_v.json()["deleted_count"] == 1
            assert target.is_file()  # Exported game file untouched
            assert client.get(f"/api/versions/{v3_id}/audio").status_code == 404

            # 9. Delete entire set -> removes all remaining versions in that set cleanly
            r_del_s = client.delete("/api/sets/web_sword")
            assert r_del_s.status_code == 200, r_del_s.text
            assert r_del_s.json()["deleted_count"] >= 2
            assert client.get("/api/state").json()["tree"]["sets"] == []
            assert client.delete("/api/sets/web_sword").status_code == 404


def test_5_mcp_server_tools_end_to_end(tmp_path: Path) -> None:
    project_root = tmp_path / "McpGame"
    project_root.mkdir()

    async def _run_mcp_flow() -> None:
        with _make_worker_http_client() as worker_client:
            mcp = create_mcp_server(
                default_project=project_root,
                worker_http_client=worker_client,
            )
            tools = await mcp.list_tools()
            tool_names = {t.name for t in tools}
            expected = {
                "audio_bible_manage",
                "estimate_sfx",
                "generate_sfx",
                "get_job",
                "ingest_audio",
                "inspect_audio_qa",
                "process_audio",
                "list_versions",
                "review_version",
                "export_asset",
                "export_compliance_report",
                "open_preview",
            }
            assert expected.issubset(tool_names)

            def _extract_json(res):
                if res.structured_content is not None:
                    return res.structured_content
                return json.loads(res.content[0].text)

            r_init = await mcp.call_tool(
                "audio_bible_manage",
                {"action": "init", "genre": "Dark Fantasy", "default_preset": "unity_3d_sfx"},
            )
            assert not r_init.is_error

            r_est = await mcp.call_tool(
                "estimate_sfx",
                {
                    "prompt": "sharp blade parry",
                    "set_slug": "parry",
                    "count": 2,
                    "duration_sec": 0.8,
                    "provider": "stable_audio_open_small",
                },
            )
            assert not r_est.is_error
            est_data = _extract_json(r_est)
            quote_id = est_data["quote_id"]

            r_gen = await mcp.call_tool("generate_sfx", {"quote_id": quote_id})
            assert not r_gen.is_error
            gen_data = _extract_json(r_gen)
            assert gen_data["status"] == "succeeded"
            ver_id = gen_data["result"]["candidates"][0]["derived_version_id"]

            r_rev = await mcp.call_tool(
                "review_version", {"version_id": ver_id, "approve": True, "note": "MCP approved"}
            )
            assert not r_rev.is_error

            r_exp = await mcp.call_tool("export_asset", {"version_id": ver_id})
            assert not r_exp.is_error
            exp_data = _extract_json(r_exp)
            exported_file = project_root / "Assets" / "Audio" / exp_data["target_rel_path"]
            assert exported_file.is_file()

    asyncio.run(_run_mcp_flow())


def test_6_hosted_mode_password_auth_download_and_modal_studio_syntax(tmp_path: Path) -> None:
    # 1. Verify deploy/modal_studio.py is valid Python syntax with 2-tier architecture
    modal_studio = Path("deploy/modal_studio.py")
    assert modal_studio.is_file()
    studio_src = modal_studio.read_text(encoding="utf-8")
    ast.parse(studio_src)
    assert "CueCraftGpuWorker" in studio_src
    assert "_build_modal_gpu_client" in studio_src
    assert "data_volume.commit" in studio_src
    assert "multi_user_root" in studio_src

    # 2. Verify hosted mode, team password cookie auth, download endpoint, and mutation hook
    project_root = tmp_path / "HostedTeamStudio"
    SoundForgeService.init_project(project_root, genre="Action RPG")
    svc = SoundForgeService.open(project_root)
    src_wav = tmp_path / "drop_click.wav"
    src_wav.write_bytes(_tiny_valid_wav_bytes(freq_hz=880.0, duration_sec=0.4))
    v1, _ = svc.ingest_audio(
        src_wav, set_slug="ui_drop", asset_slug="ui_drop_01", preset_id="sfx_2d_ui"
    )

    commits: list[int] = []
    with _make_worker_http_client() as worker_client:
        web_app = create_web_app(
            project_root,
            worker_http_client=worker_client,
            hosted_mode=True,
            access_password="team-secret-123",
            on_state_mutated=lambda: commits.append(1),
        )
        with TestClient(web_app) as client:
            # Public healthz works without auth
            r_hz = client.get("/api/healthz")
            assert r_hz.status_code == 200
            assert r_hz.json() == {
                "status": "ok",
                "hosted_mode": True,
                "auth_enabled": True,
                "multi_user": False,
            }

            # Unauthenticated browser gets login screen; API gets 401
            r_login_page = client.get("/")
            assert r_login_page.status_code == 200
            assert "팀 로그인" in r_login_page.text
            assert client.get("/api/state").status_code == 401
            assert client.get(f"/api/versions/{v1.id}/download").status_code == 401

            # Wrong password rejected
            r_bad = client.post("/api/auth/login", json={"password": "wrong"})
            assert r_bad.status_code == 401

            # Correct password sets session cookie
            r_ok = client.post("/api/auth/login", json={"password": "team-secret-123"})
            assert r_ok.status_code == 200

            # Authenticated UI & state report hosted_mode + auth_enabled
            r_ui = client.get("/")
            assert r_ui.status_code == 200
            assert "CueCraft Studio" in r_ui.text
            assert "downloadCurrentVersion" in r_ui.text
            assert "logoutStudio" in r_ui.text

            r_st = client.get("/api/state")
            assert r_st.status_code == 200
            assert r_st.json()["hosted_mode"] is True
            assert r_st.json()["auth_enabled"] is True

            # Browser attachment download serves valid WAV bytes
            r_dl = client.get(f"/api/versions/{v1.id}/download")
            assert r_dl.status_code == 200
            assert "attachment;" in r_dl.headers.get("content-disposition", "")
            assert r_dl.content[:4] == b"RIFF"

            # Mutating request triggers persistence hook (Modal Volume commit)
            assert len(commits) == 0
            r_rev = client.post(
                f"/api/versions/{v1.id}/review",
                json={"approve": True, "note": "Hosted approved"},
            )
            assert r_rev.status_code == 200
            assert len(commits) == 1

            # Logout invalidates cookie cleanly
            r_out = client.post("/api/auth/logout")
            assert r_out.status_code == 200
            assert client.get("/api/state").status_code == 401


def test_7_multi_user_workspace_isolation_and_signed_cookie_auth(tmp_path: Path) -> None:
    default_root = tmp_path / "DefaultShared"
    users_root = tmp_path / "UsersRoot"
    SoundForgeService.init_project(default_root, genre="Shared")

    inited_users: list[str] = []
    commits: list[int] = []

    def _on_init(user_dir: Path, username: str) -> None:
        inited_users.append(username)
        svc = SoundForgeService.open(user_dir)
        svc.update_worker_config(
            mode="remote",
            worker_url="http://127.0.0.1:8100",
            sfx_provider="stable_audio_open_small",
            bgm_provider="ace_step_1_5",
        )

    with _make_worker_http_client() as worker_client:
        web_app = create_web_app(
            default_root,
            worker_http_client=worker_client,
            hosted_mode=True,
            access_password="team_ratio",
            on_state_mutated=lambda: commits.append(1),
            multi_user_root=users_root,
            on_init_user_workspace=_on_init,
        )

        with TestClient(web_app) as client_a, TestClient(web_app) as client_b:
            # 1. Healthz & login page show multi-user mode
            r_hz = client_a.get("/api/healthz")
            assert r_hz.status_code == 200
            assert r_hz.json() == {
                "status": "ok",
                "hosted_mode": True,
                "auth_enabled": True,
                "multi_user": True,
            }
            r_login = client_a.get("/")
            assert r_login.status_code == 200
            assert 'id="uname"' in r_login.text
            assert 'id="pw"' in r_login.text
            assert client_a.get("/api/state").status_code == 401

            # 2. Invalid usernames & wrong passwords are rejected
            for bad_name in ("", "a", "../etc", "한글닉", "bad user"):
                r_bad_u = client_a.post(
                    "/api/auth/login", json={"username": bad_name, "password": "team_ratio"}
                )
                assert r_bad_u.status_code == 400
            r_bad_pw = client_a.post(
                "/api/auth/login", json={"username": "alice", "password": "wrong"}
            )
            assert r_bad_pw.status_code == 401

            # 3. Forged cookies are rejected
            client_a.cookies.set("cuecraft_auth", "alice.0000deadbeef")
            assert client_a.get("/api/state").status_code == 401
            client_a.cookies.clear()

            # 4. Alice logs in (uppercase normalized to lowercase), creates audio + bible + GDD
            r_la = client_a.post(
                "/api/auth/login", json={"username": "Alice", "password": "team_ratio"}
            )
            assert r_la.status_code == 200
            assert r_la.json() == {"authenticated": True, "username": "alice"}
            assert inited_users == ["alice"]

            alice_cookie = client_a.cookies.get("cuecraft_auth") or ""
            assert alice_cookie.startswith("alice.")
            # Tampering username prefix with Alice's signature must fail
            tampered_sig = alice_cookie.split(".", 1)[1]
            client_b.cookies.set("cuecraft_auth", f"bob.{tampered_sig}")
            assert client_b.get("/api/state").status_code == 401
            client_b.cookies.clear()

            # Alice ingests a sound, edits Audio Bible, uploads GDD doc
            wav_bytes = _tiny_valid_wav_bytes(freq_hz=660.0, duration_sec=0.35)
            r_ing = client_a.post(
                "/api/ingest",
                files={"file": ("alice_sword.wav", wav_bytes, "audio/wav")},
                data={
                    "set_slug": "alice_sword",
                    "asset_slug": "alice_sword_01",
                    "preset_id": "unity_3d_sfx",
                },
            )
            assert r_ing.status_code == 200
            alice_ver_id = r_ing.json()["version"]["id"]

            r_bib = client_a.put(
                "/api/bible",
                json={"genre": "Dark Wuxia Action", "tone_keywords": ["metallic", "gritty"]},
            )
            assert r_bib.status_code == 200

            r_doc = client_a.post(
                "/api/profile/docs",
                files={
                    "file": (
                        "wuxia_gdd.md",
                        b"# Wuxia GDD\nDark martial arts.",
                        "text/markdown",
                    )
                },
            )
            assert r_doc.status_code == 200

            # 5. Bob logs in and must see a completely clean, isolated workspace
            r_lb = client_b.post(
                "/api/auth/login", json={"username": "bob", "password": "team_ratio"}
            )
            assert r_lb.status_code == 200
            assert r_lb.json() == {"authenticated": True, "username": "bob"}
            assert inited_users == ["alice", "bob"]

            st_b = client_b.get("/api/state").json()
            assert st_b["current_user"] == "bob"
            assert st_b["multi_user"] is True
            assert st_b["tree"]["sets"] == []
            assert st_b["audio_bible"]["genre"] != "Dark Wuxia Action"
            assert st_b["audio_bible"]["project_name"] == "CueCraft · bob"
            assert client_b.get("/api/profile/docs").json()["docs"] == []

            # Bob cannot download or delete Alice's version
            assert client_b.get(f"/api/versions/{alice_ver_id}/download").status_code == 404
            assert client_b.delete(f"/api/versions/{alice_ver_id}").status_code == 404

            # 6. Alice still sees her full workspace intact
            st_a = client_a.get("/api/state").json()
            assert st_a["current_user"] == "alice"
            assert len(st_a["tree"]["sets"]) == 1
            assert st_a["tree"]["sets"][0]["slug"] == "alice_sword"
            assert st_a["audio_bible"]["genre"] == "Dark Wuxia Action"
            assert len(client_a.get("/api/profile/docs").json()["docs"]) == 1
            assert (users_root / "alice" / ".sound-agent" / "state.sqlite").is_file()
            assert (users_root / "bob" / ".sound-agent" / "state.sqlite").is_file()
            assert len(commits) >= 4

    # 7. Optional per-user password map (STUDIO_USERS style) restricts unlisted users
    per_user_app = create_web_app(
        default_root,
        hosted_mode=True,
        access_password="",
        multi_user_root=tmp_path / "StrictUsers",
        user_passwords={"carol": "carol_pw_1"},
    )
    with TestClient(per_user_app) as client_c:
        assert (
            client_c.post(
                "/api/auth/login", json={"username": "dave", "password": "carol_pw_1"}
            ).status_code
            == 401
        )
        assert (
            client_c.post(
                "/api/auth/login", json={"username": "carol", "password": "wrong"}
            ).status_code
            == 401
        )
        r_ok_c = client_c.post(
            "/api/auth/login", json={"username": "carol", "password": "carol_pw_1"}
        )
        assert r_ok_c.status_code == 200
        assert client_c.get("/api/state").json()["current_user"] == "carol"
