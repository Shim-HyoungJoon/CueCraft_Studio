"""Phase 1C tests: LUFS, seamless loop DSP/QA, BGM worker, Web Studio, MCP, and Modal."""

from __future__ import annotations

import ast
import asyncio
import io
import json
import sqlite3
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from soundforge.core.models import ProcessOptions
from soundforge.core.service import SoundForgeService
from soundforge.core.storage import StateStore
from soundforge.mcp_server.server import create_mcp_server
from soundforge.web.server import create_web_app
from soundforge.worker.engines import EngineOutput
from soundforge.worker.server import create_worker_app


class _MockAceStepEngine:
    """Fast deterministic stereo BGM mock for `ace-step/ACE-Step-1.5` in worker tests."""

    def generate(
        self,
        *,
        prompt: str,
        duration_sec: float = 16.0,
        bpm: int | None = None,
        instrumental: bool = True,
        seed: int | None = None,
        lyrics: str = "",
    ) -> EngineOutput:
        eff_seed = 777 if seed is None else int(seed)
        sr = 48000
        dur = max(2.0, min(float(duration_sec), 60.0))
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        env = 0.45 + 0.08 * np.sin(2.0 * np.pi * (bpm or 110) / 60.0 * t)
        sig_l = env * (0.4 * np.sin(2 * np.pi * 220.0 * t) + 0.25 * np.sin(2 * np.pi * 329.63 * t))
        sig_r = env * (0.4 * np.sin(2 * np.pi * 220.0 * t) + 0.25 * np.sin(2 * np.pi * 261.63 * t))
        buf = io.BytesIO()
        sf.write(buf, np.column_stack([sig_l, sig_r]), sr, format="WAV", subtype="PCM_16")
        return EngineOutput(
            wav_bytes=buf.getvalue(),
            sample_rate=sr,
            channels=2,
            duration_ms=int(round(n / sr * 1000)),
            seed=eff_seed,
            model_id="ace-step/ACE-Step-1.5",
            license_id="MIT",
        )


def _make_worker_client() -> TestClient:
    return TestClient(
        create_worker_app(bgm_engine=_MockAceStepEngine()),
        base_url="http://127.0.0.1:8100",
    )


def test_1_lufs_normalization_and_seamless_loop_crossfade(tmp_path: Path) -> None:
    project_root = tmp_path / "LoopBgmGame"
    SoundForgeService.init_project(project_root)
    svc = SoundForgeService.open(project_root)

    # Create a 6s stereo track that starts loud (-4 dBFS) and decays to quiet (-28 dBFS)
    # so wrapping without crossfade has a huge RMS jump (> 15 dB).
    sr = 48000
    dur = 6.0
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    env = np.linspace(0.65, 0.04, t.size)
    sig_l = (0.6 * np.sin(2 * np.pi * 220.0 * t) + 0.4 * np.sin(2 * np.pi * 329.63 * t)) * env
    sig_r = (0.6 * np.sin(2 * np.pi * 220.0 * t) + 0.4 * np.sin(2 * np.pi * 261.63 * t)) * env
    raw_wav = tmp_path / "unlooped_bgm.wav"
    sf.write(str(raw_wav), np.column_stack([sig_l, sig_r]), sr, subtype="PCM_16")

    v1, qa1 = svc.ingest_audio(
        raw_wav,
        set_slug="boss_bgm",
        asset_slug="boss_theme_01",
        role="bgm",
        preset_id="bgm_loop",
    )
    assert qa1.lufs_i is not None
    assert qa1.loop_seam_diff_db is not None and qa1.loop_seam_diff_db > 10.0
    assert qa1.verdict == "needs_review"

    # Apply 1000ms equal-power loop crossfade + -14 LUFS normalization + OGG conversion
    v2, qa2 = svc.process_audio(
        v1.id,
        ProcessOptions(
            loop_crossfade_ms=1000.0,
            target_lufs=-14.0,
            attenuate_peak_to_preset=True,
            preset_id="bgm_loop",
        ),
    )
    assert v2.channels == 2
    assert v2.sample_rate == 48000
    assert v2.codec == "vorbis"
    assert 4850 <= v2.duration_ms <= 5150
    assert qa2.lufs_i is not None and -15.5 <= qa2.lufs_i <= -12.5
    assert qa2.loop_seam_diff_db is not None and qa2.loop_seam_diff_db < 4.0
    assert qa2.peak_dbfs is not None and qa2.peak_dbfs <= -0.9
    assert qa2.verdict == "pass"


def test_2_worker_http_bgm_generation_and_export_e2e(tmp_path: Path) -> None:
    project_root = tmp_path / "BgmWorkerProj"
    SoundForgeService.init_project(project_root, genre="Dark Fantasy RPG")
    svc = SoundForgeService.open(project_root)

    with _make_worker_client() as worker_client:
        quote = svc.estimate_bgm(
            prompt="dark fantasy boss battle orchestra, tense strings",
            set_slug="boss_theme",
            count=1,
            duration_sec=8.0,
            bpm=128,
            loop_crossfade_ms=1000.0,
            preset_id="bgm_loop",
            provider_override="ace_step_1_5",
            http_client=worker_client,
        )
        assert quote["modality"] == "bgm"
        assert quote["license_id"] == "MIT"
        assert quote["commercial_cleared"] is True
        assert quote["estimated_max_usd"] == 0.0

        job = svc.generate_bgm(
            quote_id=quote["quote_id"],
            seed_base=777,
            http_client=worker_client,
        )
        assert job.status == "succeeded"
        assert job.result["succeeded_count"] == 1
        cand = job.result["candidates"][0]
        assert cand["raw_version_id"] == "boss_theme_01@v1"
        assert cand["derived_version_id"] == "boss_theme_01@v2"
        assert cand["qa_verdict"] == "pass"

        # Approve & export OGG BGM cleanly
        svc.review_version("boss_theme_01@v2", approve=True, note="Clean seamless loop")
        exp = svc.export_asset("boss_theme_01@v2")
        assert exp.target_rel_path == "BGM/boss_theme_01.ogg"
        assert (project_root / "Assets" / "Audio" / "BGM" / "boss_theme_01.ogg").is_file()


def test_3_web_studio_bgm_api_and_worker_config_switch(tmp_path: Path) -> None:
    project_root = tmp_path / "WebBgmProj"
    SoundForgeService.init_project(project_root)

    with _make_worker_client() as worker_client:
        web_app = create_web_app(project_root, worker_http_client=worker_client)
        with TestClient(web_app) as client:
            r_html = client.get("/")
            assert r_html.status_code == 200
            assert "루프 이음새 점프" in r_html.text
            assert "BGM / 루프" in r_html.text
            assert "워커 설정 (Local/Modal)" in r_html.text

            r_est = client.post(
                "/api/bgm/estimate",
                json={
                    "prompt": "calm medieval village exploration",
                    "set_slug": "town_theme",
                    "count": 1,
                    "duration_sec": 6.0,
                    "bpm": 92,
                    "loop_crossfade_ms": 800.0,
                    "preset_id": "bgm_loop",
                    "provider_override": "ace_step_1_5",
                },
            )
            assert r_est.status_code == 200, r_est.text
            quote_id = r_est.json()["quote_id"]

            r_gen = client.post("/api/bgm/generate", json={"quote_id": quote_id})
            assert r_gen.status_code == 200, r_gen.text
            ver_id = r_gen.json()["result"]["candidates"][0]["derived_version_id"]

            r_wave = client.get(f"/api/versions/{ver_id}/waveform")
            assert r_wave.status_code == 200
            assert len(r_wave.json()["peaks"]) > 32

            r_audio = client.get(f"/api/versions/{ver_id}/audio")
            assert r_audio.status_code == 200
            assert r_audio.content[:4] == b"OggS"

            # Switch worker URL to Modal remote endpoint cleanly via Web API
            r_bad = client.put("/api/worker-config", json={"worker_url": "ftp://invalid"})
            assert r_bad.status_code == 400

            r_cfg = client.put(
                "/api/worker-config",
                json={
                    "mode": "remote",
                    "worker_url": "https://demo--soundforge-gpu-worker-api.modal.run/",
                },
            )
            assert r_cfg.status_code == 200
            assert r_cfg.json()["worker"]["mode"] == "remote"
            assert (
                r_cfg.json()["worker"]["worker_url"]
                == "https://demo--soundforge-gpu-worker-api.modal.run"
            )


def test_4_mcp_bgm_and_configure_worker_tools_e2e(tmp_path: Path) -> None:
    project_root = tmp_path / "McpBgmProj"
    project_root.mkdir()

    async def _run() -> None:
        with _make_worker_client() as worker_client:
            mcp = create_mcp_server(
                default_project=project_root,
                worker_http_client=worker_client,
            )
            tools = {t.name for t in await mcp.list_tools()}
            assert {"estimate_bgm", "generate_bgm", "configure_worker"}.issubset(tools)

            def _extract(res):
                if res.structured_content is not None:
                    return res.structured_content
                return json.loads(res.content[0].text)

            assert not (await mcp.call_tool("audio_bible_manage", {"action": "init"})).is_error

            r_est = await mcp.call_tool(
                "estimate_bgm",
                {
                    "prompt": "tense dungeon exploration loop",
                    "set_slug": "dungeon",
                    "count": 1,
                    "duration_sec": 6.0,
                    "loop_crossfade_ms": 800.0,
                    "provider": "ace_step_1_5",
                },
            )
            assert not r_est.is_error
            qid = _extract(r_est)["quote_id"]

            r_gen = await mcp.call_tool("generate_bgm", {"quote_id": qid})
            assert not r_gen.is_error
            ver_id = _extract(r_gen)["result"]["candidates"][0]["derived_version_id"]

            r_cfg = await mcp.call_tool(
                "configure_worker",
                {"mode": "remote", "worker_url": "https://team--soundforge.modal.run"},
            )
            assert not r_cfg.is_error
            assert _extract(r_cfg)["worker"]["worker_url"] == "https://team--soundforge.modal.run"

            assert not (
                await mcp.call_tool("review_version", {"version_id": ver_id, "approve": True})
            ).is_error
            r_exp = await mcp.call_tool("export_asset", {"version_id": ver_id})
            assert not r_exp.is_error
            rel = _extract(r_exp)["target_rel_path"]
            assert (project_root / "Assets" / "Audio" / rel).is_file()

    asyncio.run(_run())


def test_5_sqlite_v1_to_v2_migration_and_modal_template_syntax(tmp_path: Path) -> None:
    # 1. Verify deploy/modal_worker.py is valid Python syntax
    modal_path = Path("deploy/modal_worker.py")
    assert modal_path.is_file()
    ast.parse(modal_path.read_text(encoding="utf-8"))

    # 2. Verify legacy v1 SQLite database (missing loop_seam_diff_db) migrates cleanly
    db_path = tmp_path / "legacy.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (1, '2026-12-01T00:00:00+00:00');
        CREATE TABLE qa_reports (
            id TEXT PRIMARY KEY,
            version_id TEXT NOT NULL,
            verdict TEXT NOT NULL,
            decode_verified INTEGER NOT NULL,
            peak_dbfs REAL,
            lufs_i REAL,
            clipping_suspected INTEGER NOT NULL DEFAULT 0,
            inherited_clipping_warning INTEGER NOT NULL DEFAULT 0,
            clipping_runs_json TEXT NOT NULL DEFAULT '[]',
            leading_silence_ms REAL,
            leading_silence_candidate_ms REAL,
            is_all_silent INTEGER NOT NULL DEFAULT 0,
            warnings_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    StateStore(db_path).initialize()
    conn = sqlite3.connect(str(db_path))
    cols = {row[1] for row in conn.execute("PRAGMA table_info(qa_reports)").fetchall()}
    versions = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    conn.close()
    assert "loop_seam_diff_db" in cols
    assert {1, 2}.issubset(versions)
