"""Phase 2 DSP/QA/EQ tests: 2-pass loudnorm, 4x True-Peak mastering, spectral QA + spectrogram PNG,
3-band RBJ biquad EQ + Web /process API, and SQLite v2->v3 migration."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from soundforge.cli import app as cli_app
from soundforge.core.models import ProcessOptions
from soundforge.core.service import SoundForgeService
from soundforge.core.storage import StateStore
from soundforge.mcp_server.server import create_mcp_server
from soundforge.synth.dsp_ops import (
    apply_3band_eq,
    envelope_duck,
    measure_band_energies_db,
    measure_true_peak_dbtp,
    rms_compress,
    room_reverb,
    true_peak_limit,
)
from soundforge.web.server import create_web_app


def test_1_dsp_ops_true_peak_limiter_reverb_ducking_and_bands() -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr

    # Construct hot signal that exceeds 0 dBFS / 0 dBTP
    hot = 1.6 * np.sin(2 * np.pi * 440.0 * t)
    assert (measure_true_peak_dbtp(hot, sr) or -99.0) > 2.0
    limited = true_peak_limit(hot, sr, ceiling_dbtp=-1.0)
    post_tp = measure_true_peak_dbtp(limited, sr)
    assert post_tp is not None and post_tp <= -0.95

    # Quiet signal below ceiling must remain untouched (no boost)
    quiet = 0.08 * np.sin(2 * np.pi * 440.0 * t)
    limited_q = true_peak_limit(quiet, sr, ceiling_dbtp=-1.0)
    assert np.allclose(quiet, limited_q, atol=1e-6)

    # Reverb + RMS compression + envelope ducking
    wet = room_reverb(quiet, sr, size=0.6, mix=0.35)
    assert wet.shape == (sr, 2)
    comp = rms_compress(wet, sr, threshold_db=-24.0, ratio=3.0)
    assert comp.shape == (sr, 2)

    guide = np.zeros(sr, dtype=np.float64)
    guide[sr // 4 : (3 * sr) // 4] = 0.6 * np.sin(2 * np.pi * 300.0 * t[: sr // 2])
    bed = 0.5 * np.sin(2 * np.pi * 180.0 * t)
    ducked = envelope_duck(bed, guide, sr, duck_db=-8.0, threshold_db=-35.0)
    rms_active = float(np.sqrt(np.mean(ducked[sr // 3 : (2 * sr) // 3] ** 2)))
    rms_idle = float(np.sqrt(np.mean(ducked[: sr // 6] ** 2)))
    assert rms_active < rms_idle * 0.6

    # 6-band spectral energy distinguishes low (100 Hz) vs mid (1000 Hz)
    low_bands = measure_band_energies_db(0.5 * np.sin(2 * np.pi * 100.0 * t), sr)
    mid_bands = measure_band_energies_db(0.5 * np.sin(2 * np.pi * 1000.0 * t), sr)
    assert low_bands["low"] > low_bands["mid"] + 25.0
    assert mid_bands["mid"] > mid_bands["low"] + 25.0


def test_2_two_pass_loudnorm_dsp_and_spectrogram_qa(tmp_path: Path) -> None:
    project_root = tmp_path / "MasterGame"
    SoundForgeService.init_project(project_root)
    svc = SoundForgeService.open(project_root)

    # Create a quiet raw BGM WAV (~ -26 LUFS) with low rumble
    sr = 48000
    dur = 4.0
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    sig = (
        0.04 * np.sin(2 * np.pi * 220.0 * t)
        + 0.03 * np.sin(2 * np.pi * 330.0 * t)
        + 0.02 * np.sin(2 * np.pi * 18.0 * t)
    )
    raw_wav = tmp_path / "quiet_track.wav"
    sf.write(str(raw_wav), np.column_stack([sig, sig]), sr, subtype="PCM_16")

    v1, _ = svc.ingest_audio(
        raw_wav, set_slug="quiet_bgm", asset_slug="quiet_01", role="bgm", preset_id="bgm_loop"
    )
    v2, qa2 = svc.process_audio(
        v1.id,
        ProcessOptions(
            highpass_hz=40.0,
            room_size=0.4,
            room_mix=0.15,
            target_lufs=-14.0,
            use_loudnorm=True,
            true_peak_limit_dbtp=-1.0,
            preset_id="bgm_loop",
        ),
    )
    assert v2.edit_params["use_loudnorm"] is True
    assert v2.edit_params["loudnorm_stats"] is not None
    assert qa2.lufs_i is not None and -15.5 <= qa2.lufs_i <= -12.5
    assert qa2.true_peak_dbtp is not None and qa2.true_peak_dbtp <= -0.9
    assert qa2.crest_factor_db is not None and qa2.crest_factor_db > 0.0
    assert "mid" in qa2.band_energy_db and "low" in qa2.band_energy_db

    # Render FFmpeg log-scale spectrogram PNG and verify persisted QA link
    spec_res = svc.render_spectrogram(v2.id)
    spec_path = Path(spec_res["spectrogram_path"])
    assert spec_path.is_file()
    assert spec_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    latest_qa = svc.store.get_latest_qa_report(v2.id)
    assert (
        latest_qa is not None and latest_qa.spectrogram_rel_path == spec_res["spectrogram_rel_path"]
    )


def test_3_mcp_cli_and_sqlite_v2_to_v3_migration(tmp_path: Path) -> None:
    # 1. Verify legacy v2 SQLite DB migrates cleanly to v3
    legacy_db = tmp_path / "v2.sqlite"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (1, '2026-12-01T00:00:00+00:00');
        INSERT INTO schema_migrations VALUES (2, '2026-12-02T00:00:00+00:00');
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
            loop_seam_diff_db REAL,
            is_all_silent INTEGER NOT NULL DEFAULT 0,
            warnings_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    StateStore(legacy_db).initialize()
    conn = sqlite3.connect(str(legacy_db))
    cols = {row[1] for row in conn.execute("PRAGMA table_info(qa_reports)").fetchall()}
    vers = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    conn.close()
    assert {
        "true_peak_dbtp",
        "crest_factor_db",
        "band_energy_json",
        "spectrogram_rel_path",
    }.issubset(cols)
    assert {1, 2, 3}.issubset(vers)

    # Create a tiny test WAV for MCP + CLI spectrogram/process verification
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    sample_wav = tmp_path / "tone_sample.wav"
    sf.write(str(sample_wav), 0.4 * np.sin(2.0 * np.pi * 440.0 * t), sr, subtype="PCM_16")

    # 2. MCP tools E2E (zero sockets, pure in-process asyncio)
    mcp_proj = tmp_path / "McpPhase2"
    mcp_proj.mkdir()

    async def _run_mcp() -> None:
        mcp = create_mcp_server(default_project=mcp_proj)
        tools = {t.name for t in await mcp.list_tools()}
        assert {"render_spectrogram", "process_audio", "estimate_sfx", "estimate_bgm"}.issubset(
            tools
        )
        assert "compose_bgm" not in tools
        assert "synthesize_sfx" not in tools
        assert "manage_instruments" not in tools

        def _extract(res):
            if res.structured_content is not None:
                return res.structured_content
            return json.loads(res.content[0].text)

        assert not (await mcp.call_tool("audio_bible_manage", {"action": "init"})).is_error

        r_ing = await mcp.call_tool(
            "ingest_audio",
            {
                "file_path": str(sample_wav),
                "set_slug": "tone_set",
                "asset_slug": "tone_01",
                "preset_id": "unity_3d_sfx",
            },
        )
        assert not r_ing.is_error
        v_id = _extract(r_ing)["version"]["id"]

        r_proc = await mcp.call_tool(
            "process_audio",
            {"version_id": v_id, "eq_low_db": 3.0, "eq_high_db": -2.0, "preset_id": "unity_3d_sfx"},
        )
        assert not r_proc.is_error
        v2_id = _extract(r_proc)["version"]["id"]

        r_spec = await mcp.call_tool("render_spectrogram", {"version_id": v2_id})
        assert not r_spec.is_error
        assert Path(_extract(r_spec)["spectrogram_path"]).is_file()

    asyncio.run(_run_mcp())

    # 3. CLI commands smoke test
    runner = CliRunner()
    cli_proj = tmp_path / "CliPhase2"
    assert runner.invoke(cli_app, ["init", str(cli_proj)]).exit_code == 0
    r_ing_cli = runner.invoke(
        cli_app,
        [
            "ingest",
            str(sample_wav),
            "--set",
            "tone_set",
            "--asset",
            "tone_01",
            "--project",
            str(cli_proj),
        ],
    )
    assert r_ing_cli.exit_code == 0, r_ing_cli.stdout
    r_spec_cli = runner.invoke(
        cli_app,
        ["spectrogram", "tone_01@v1", "--project", str(cli_proj)],
    )
    assert r_spec_cli.exit_code == 0, r_spec_cli.stdout


def test_4_three_band_eq_dsp_and_web_process_api(tmp_path: Path) -> None:
    # 1. Pure DSP verification of 3-band RBJ biquad EQ
    sr = 48000
    t = np.arange(int(sr * 1.0), dtype=np.float64) / sr
    # Broadband 3-tone test signal: 90 Hz (low), 1200 Hz (mid), 8000 Hz (high)
    sig = (
        0.15 * np.sin(2.0 * np.pi * 90.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 8000.0 * t)
    )
    flat = apply_3band_eq(sig, sr, low_db=0.0, mid_db=0.0, high_db=0.0)
    assert np.allclose(flat, sig, atol=1e-12)

    base_bands = measure_band_energies_db(sig, sr)
    boosted_low = apply_3band_eq(sig, sr, low_db=8.0)
    low_bands = measure_band_energies_db(boosted_low, sr)
    assert low_bands["low"] - base_bands["low"] > 5.0
    assert abs(low_bands["high"] - base_bands["high"]) < 1.0

    cut_high = apply_3band_eq(sig, sr, high_db=-8.0)
    high_bands = measure_band_energies_db(cut_high, sr)
    assert base_bands["high"] - high_bands["high"] > 5.0
    assert abs(high_bands["low"] - base_bands["low"]) < 1.0

    # 2. End-to-end Web Studio /process API + live EQ UI serving verification
    proj = tmp_path / "EqStudioGame"
    SoundForgeService.init_project(proj)
    svc = SoundForgeService.open(proj)
    src_wav = tmp_path / "sfx_eq_src.wav"
    sf.write(str(src_wav), sig, sr, subtype="PCM_16")
    v1, _ = svc.ingest_audio(src_wav, set_slug="hit", asset_slug="hit_01", preset_id="unity_3d_sfx")

    web_app = create_web_app(proj)
    with TestClient(web_app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "CueCraft Studio" in r_html.text
        assert "eqCanvas" in r_html.text
        assert "EQ · 음색" in r_html.text

        r_proc = client.post(
            f"/api/versions/{v1.id}/process",
            json={
                "start_ms": 50,
                "end_ms": 650,
                "fade_in_ms": 10,
                "fade_out_ms": 30,
                "highpass_hz": 40,
                "lowpass_hz": 12000,
                "eq_low_db": 4.5,
                "eq_mid_db": -1.5,
                "eq_high_db": 3.0,
                "true_peak_limit_dbtp": -1.0,
                "preset_id": "unity_3d_sfx",
            },
        )
        assert r_proc.status_code == 200, r_proc.text
        ver_data = r_proc.json()["version"]
        assert ver_data["parent_version_id"] == v1.id
        assert 550 <= ver_data["duration_ms"] <= 650
        assert ver_data["edit_params"]["eq_low_db"] == 4.5
        assert ver_data["edit_params"]["eq_mid_db"] == -1.5
        assert ver_data["edit_params"]["eq_high_db"] == 3.0
        assert ver_data["edit_params"]["lowpass_hz"] == 12000
        assert r_proc.json()["qa"]["verdict"] == "pass"
