"""Step 2 tests: Game context auto-profiler, 4-axis instrument/sample-pack/quality recommender,
dynamic palette score composition, feedback-weighted ranking, and CLI/Web/MCP E2E."""

from __future__ import annotations

import ast
import asyncio
import io
import json
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from soundforge.cli import app as cli_app
from soundforge.core.gdd import extract_text_from_gdd_bytes
from soundforge.core.recommender import (
    enrich_prompt_for_generation,
    infer_modality_from_prompt,
    route_prompt_automatically,
)
from soundforge.core.service import SoundForgeService
from soundforge.core.translator import translate_sound_prompt
from soundforge.mcp_server.server import create_mcp_server
from soundforge.web.server import create_web_app
from soundforge.worker.engines import EngineOutput
from soundforge.worker.server import create_worker_app


def _write_test_wav(path: Path, freq_hz: float = 440.0, dur_sec: float = 0.6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 48000
    t = np.arange(int(sr * dur_sec), dtype=np.float64) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * freq_hz * t) * np.exp(-t * 3.0)
    sf.write(str(path), sig, sr, subtype="PCM_16")


def test_1_profiler_detects_unity_wuxia_and_applies_to_audio_bible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    proj = tmp_path / "BambooBladeRPG"
    (proj / "ProjectSettings").mkdir(parents=True)
    (proj / "ProjectSettings" / "ProjectSettings.asset").write_text(
        "productName: BambooBladeRPG\ntargetPlatform: Steam PC HDRP realistic 3D\n",
        encoding="utf-8",
    )
    (proj / "Assets" / "Scripts" / "Combat").mkdir(parents=True)
    (proj / "Assets" / "Scripts" / "Combat" / "KatanaParryController.cs").write_text(
        "// wuxia samurai katana parry combat boss", encoding="utf-8"
    )
    (proj / "README.md").write_text(
        "# Bamboo Blade\nA realistic 3D eastern wuxia action RPG with heavy sword parry duels.\n",
        encoding="utf-8",
    )
    _write_test_wav(proj / "Assets" / "Audio" / "existing_clang.wav", freq_hz=620.0)

    SoundForgeService.init_project(proj)
    svc = SoundForgeService.open(proj)
    prof = svc.analyze_game_profile(apply_to_bible=True)

    assert prof.engine_detected == "unity"
    assert prof.setting_era == "eastern_historical"
    assert prof.primary_genre in ("eastern_wuxia", "action_rpg")
    assert prof.art_style == "realistic_3d"
    assert prof.target_platform == "pc_console"
    assert prof.audio_sample_summary.sampled_files == 1
    assert prof.audio_sample_summary.common_sample_rate == 48000
    assert prof.confirmed_by_user is True
    assert len(prof.evidence) >= 3
    assert svc.paths.game_profile.is_file()

    # Audio Bible was updated cleanly with inferred Eastern Wuxia instruments/tone
    bible = svc.get_audio_bible()
    assert bible.revision >= 2
    assert "guqin" in bible.materials_and_instruments
    assert "taiko" in bible.materials_and_instruments


def test_2_profiler_detects_mobile_pixel_cozy_farm_and_mixing_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    proj = tmp_path / "SunnyPixelFarm"
    (proj / "ProjectSettings").mkdir(parents=True)
    (proj / "ProjectSettings" / "ProjectSettings.asset").write_text(
        "Android iOS mobile touch portrait pixel-perfect tilemap\n",
        encoding="utf-8",
    )
    (proj / "Assets" / "Sprites" / "PixelTilemap").mkdir(parents=True)
    (proj / "Assets" / "Scripts").mkdir(parents=True)
    (proj / "Assets" / "Scripts" / "CozyFarmHarvest.cs").write_text("", encoding="utf-8")
    (proj / "README.md").write_text(
        "# Sunny Pixel Farm\nA cozy pixel-art mobile farming and village life sim.\n",
        encoding="utf-8",
    )

    SoundForgeService.init_project(proj)
    svc = SoundForgeService.open(proj)
    prof = svc.analyze_game_profile()

    assert prof.art_style == "pixel_retro"
    assert prof.target_platform == "mobile"
    assert prof.primary_genre == "cozy_sim"
    assert prof.setting_era == "cozy_pastoral"

    # Recommend UI SFX for this mobile pixel game -> stable_audio_open_small + mobile 80Hz HP!
    sfx_rec = svc.recommend_sound_plan(
        scene_or_prompt="crop harvest ui button click", modality="sfx"
    )
    assert sfx_rec.scene_role == "ui"
    assert sfx_rec.recommended_engine == "stable_audio_open_small"
    assert sfx_rec.mixing_profile.preset_id == "sfx_2d_ui"
    assert (sfx_rec.mixing_profile.highpass_hz or 0.0) >= 80.0
    assert any("모바일" in n for n in sfx_rec.mixing_profile.notes)

    # Recommend Village BGM -> ace_step_1_5 + chiptune/pastoral palette
    bgm_rec = svc.recommend_sound_plan(scene_or_prompt="sunny morning village town", modality="bgm")
    assert bgm_rec.scene_role == "town"
    assert bgm_rec.recommended_engine == "ace_step_1_5"
    assert bgm_rec.instrument_palette is not None
    assert "chiptune" in bgm_rec.instrument_palette.melody
    assert bgm_rec.instrument_palette.room_mix <= 0.12


def test_3_recommender_integrates_step1_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    proj = tmp_path / "DarkBossGame"
    SoundForgeService.init_project(proj, genre="Dark Fantasy Action RPG")
    svc = SoundForgeService.open(proj)
    svc.analyze_game_profile(
        user_description="dark fantasy realistic 3D souls-like boss combat RPG on PC"
    )

    rec_boss = svc.recommend_sound_plan(
        scene_or_prompt="final boss battle orchestra",
        modality="bgm",
    )
    assert rec_boss.scene_role == "boss"
    assert rec_boss.recommended_engine == "ace_step_1_5"
    assert rec_boss.instrument_palette is not None
    assert rec_boss.instrument_palette.suggested_bpm >= 124

    # Feedback loop integration: reject two sounds as too_synthetic -> surfaces feedback_factors
    w1 = tmp_path / "btn_01.wav"
    w2 = tmp_path / "btn_02.wav"
    _write_test_wav(w1, freq_hz=720.0, dur_sec=0.4)
    _write_test_wav(w2, freq_hz=760.0, dur_sec=0.4)
    v1, _ = svc.ingest_audio(
        w1, set_slug="btn", asset_slug="btn_01", prompt="ui button", preset_id="sfx_2d_ui"
    )
    v2, _ = svc.ingest_audio(
        w2, set_slug="btn", asset_slug="btn_02", prompt="ui button", preset_id="sfx_2d_ui"
    )
    svc.review_version(v1.id, approve=False, tags=["too_synthetic"])
    svc.review_version(v2.id, approve=False, tags=["too_synthetic"])

    rec_sfx_after = svc.recommend_sound_plan(scene_or_prompt="ui button click", modality="sfx")
    assert rec_sfx_after.recommended_engine == "stable_audio_open_small"
    assert len(rec_sfx_after.feedback_factors) >= 1


def test_4_cli_web_and_mcp_step2_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    proj = tmp_path / "SciFiWebMcp"
    (proj / "Assets" / "Scripts").mkdir(parents=True)
    (proj / "Assets" / "Scripts" / "SpaceshipLaser.cs").write_text("", encoding="utf-8")
    (proj / "README.md").write_text("Cyberpunk sci-fi neon space shooter on PC", encoding="utf-8")

    # 1. CLI profile + recommend smoke test
    runner = CliRunner()
    assert runner.invoke(cli_app, ["init", str(proj)]).exit_code == 0
    r_prof = runner.invoke(
        cli_app,
        ["profile", "analyze", "--apply-bible", "--project", str(proj)],
    )
    assert r_prof.exit_code == 0, r_prof.stdout
    assert "cyberpunk_scifi" in r_prof.stdout

    r_show = runner.invoke(cli_app, ["profile", "show", "--project", str(proj)])
    assert r_show.exit_code == 0, r_show.stdout

    r_rec = runner.invoke(
        cli_app,
        ["recommend", "neon boss battle", "--modality", "bgm", "--project", str(proj)],
    )
    assert r_rec.exit_code == 0, r_rec.stdout
    assert "synth_lead" in r_rec.stdout

    # 2. Web Studio API & UI test
    web_app = create_web_app(proj)
    with TestClient(web_app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "🔍 게임 분석" in r_html.text
        assert "✨ 맞춤 추천" in r_html.text

        r_an = client.post(
            "/api/profile/analyze",
            json={"user_description": "cyberpunk neon space action", "apply_to_bible": False},
        )
        assert r_an.status_code == 200
        assert r_an.json()["setting_era"] == "cyberpunk_scifi"

        r_up = client.put(
            "/api/profile", json={"target_platform": "mobile", "confirmed_by_user": True}
        )
        assert r_up.status_code == 200
        assert r_up.json()["target_platform"] == "mobile"

        r_plan = client.post(
            "/api/recommend",
            json={"scene_or_prompt": "neon laser blast", "modality": "sfx"},
        )
        assert r_plan.status_code == 200
        assert r_plan.json()["mixing_profile"]["highpass_hz"] >= 80.0

    # 3. MCP tools test
    async def _run_mcp() -> None:
        mcp = create_mcp_server(default_project=proj)
        tools = {t.name for t in await mcp.list_tools()}
        assert {"analyze_game_profile", "recommend_sound_plan"}.issubset(tools)

        def _extract(res):
            if res.structured_content is not None:
                return res.structured_content
            return json.loads(res.content[0].text)

        r1 = await mcp.call_tool(
            "analyze_game_profile",
            {"user_description": "cyberpunk space shooter", "apply_to_bible": False},
        )
        assert not r1.is_error
        assert _extract(r1)["setting_era"] == "cyberpunk_scifi"

        r2 = await mcp.call_tool(
            "recommend_sound_plan",
            {"scene_or_prompt": "orbital station explore", "modality": "bgm"},
        )
        assert not r2.is_error
        assert _extract(r2)["instrument_palette"] is not None

    asyncio.run(_run_mcp())


class _Step2MockSfxEngine:
    def generate(
        self,
        *,
        prompt: str,
        duration_sec: float = 1.5,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> EngineOutput:
        sr = 44100
        n = max(1, int(sr * max(0.3, min(duration_sec, 11.0))))
        t = np.arange(n, dtype=np.float64) / sr
        sig = 0.5 * np.sin(2.0 * np.pi * 520.0 * t) * np.exp(-t * 4.5)
        buf = io.BytesIO()
        sf.write(buf, np.column_stack([sig, sig]), sr, format="WAV", subtype="PCM_16")
        return EngineOutput(
            wav_bytes=buf.getvalue(),
            sample_rate=sr,
            channels=2,
            duration_ms=int(round(n / sr * 1000)),
            seed=seed or 42,
            model_id="stabilityai/stable-audio-open-small",
            license_id="stability-community-1m",
        )


class _Step2MockBgmEngine:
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
        sr = 48000
        n = int(sr * max(2.0, min(duration_sec, 30.0)))
        t = np.arange(n, dtype=np.float64) / sr
        sig = 0.35 * np.sin(2.0 * np.pi * 220.0 * t) + 0.2 * np.sin(2.0 * np.pi * 330.0 * t)
        buf = io.BytesIO()
        sf.write(buf, np.column_stack([sig, sig]), sr, format="WAV", subtype="PCM_16")
        return EngineOutput(
            wav_bytes=buf.getvalue(),
            sample_rate=sr,
            channels=2,
            duration_ms=int(round(n / sr * 1000)),
            seed=seed or 77,
            model_id="ace-step/ACE-Step-1.5",
            license_id="MIT",
        )


def test_5_smart_prompt_auto_routing_korean_translator_and_modal_clap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # 1. Prompt modality inference & Korean -> English sound differentiation
    assert infer_modality_from_prompt("묵직한 철검 패링 소리, 짧게") == "sfx"
    assert infer_modality_from_prompt("긴장감 있는 보스전 오케스트라 BGM") == "bgm"
    assert infer_modality_from_prompt("비 오는 숲속 밤 환경음") == "ambience"

    en_sfx, slug_sfx = enrich_prompt_for_generation("묵직한 철검 패링 소리", modality="sfx")
    assert "iron sword" in en_sfx and "parry" in en_sfx
    assert slug_sfx == "iron_sword_parry"

    # Regression check: "메뉴 클릭음" vs "물방울 소리의 메뉴 클릭음" MUST differ & use AI SFX!
    r_plain = route_prompt_automatically(prompt="메뉴 클릭음", worker_connected=True)
    r_drop = route_prompt_automatically(prompt="물방울 소리의 메뉴 클릭음", worker_connected=True)
    assert r_plain["provider_key"] == "stable_audio_open_small"
    assert r_drop["provider_key"] == "stable_audio_open_small"
    assert r_plain["preset_id"] == "sfx_2d_ui"
    assert r_drop["preset_id"] == "sfx_2d_ui"
    assert "water droplet" in r_drop["enriched_prompt"]
    assert "water droplet" not in r_plain["enriched_prompt"]
    assert r_drop["enriched_prompt"] != r_plain["enriched_prompt"]
    assert r_drop["set_slug"] != r_plain["set_slug"]

    # 2. Automatic 2-model AI routing (SFX -> stable_audio_open_small, BGM -> ace_step_1_5)
    r_bgm = route_prompt_automatically(
        prompt="긴장감 있는 보스전 오케스트라 BGM",
        worker_connected=True,
    )
    assert r_bgm["job_kind"] == "bgm"
    assert r_bgm["provider_key"] == "ace_step_1_5"

    # 3. Free-tier Gemini translator path with MockTransport (zero network calls)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    def _gemini_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "prompt_en": (
                                                "crisp crystal water droplet plop ui menu click, "
                                                "clear aquatic resonance, dry short tail, game sfx"
                                            ),
                                            "set_slug": "water_drop_ui_click",
                                            "modality": "sfx",
                                            "suggested_duration_sec": 0.5,
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_gemini_handler)) as mock_llm:
        tr_gem = translate_sound_prompt(
            "물방울이 톡 떨어지는 청량한 메뉴 클릭음",
            default_modality="sfx",
            llm_http_client=mock_llm,
        )
        assert tr_gem["translator_backend"] == "gemini"
        assert "water droplet" in tr_gem["prompt_en"]
        assert tr_gem["set_slug"] == "water_drop_ui_click"
        assert tr_gem["suggested_duration_sec"] == pytest.approx(0.5)

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # 4. Web Studio POST /api/smart-estimate -> /api/sfx/generate & /api/bgm/generate E2E
    proj = tmp_path / "SmartAutoGame"
    SoundForgeService.init_project(proj, genre="Eastern Wuxia RPG")
    worker_app = create_worker_app(
        sfx_engine=_Step2MockSfxEngine(),
        bgm_engine=_Step2MockBgmEngine(),
    )
    with TestClient(worker_app, base_url="http://127.0.0.1:8100") as worker_client:
        web_app = create_web_app(proj, worker_http_client=worker_client)
        with TestClient(web_app) as client:
            r_sfx_q = client.post(
                "/api/smart-estimate",
                json={"prompt": "물방울 소리의 메뉴 클릭음", "count": 1},
            )
            assert r_sfx_q.status_code == 200, r_sfx_q.text
            q_sfx = r_sfx_q.json()
            assert q_sfx["auto_routing"]["modality"] == "sfx"
            assert q_sfx["auto_routing"]["provider_key"] == "stable_audio_open_small"
            assert "water droplet" in q_sfx["compiled_prompt"]
            r_sfx_g = client.post("/api/sfx/generate", json={"quote_id": q_sfx["quote_id"]})
            assert r_sfx_g.status_code == 200, r_sfx_g.text
            assert r_sfx_g.json()["result"]["succeeded_count"] == 1

            r_bgm_q = client.post(
                "/api/smart-estimate",
                json={"prompt": "평화로운 마을 BGM", "count": 1, "duration_sec": 6.0},
            )
            assert r_bgm_q.status_code == 200, r_bgm_q.text
            q_bgm = r_bgm_q.json()
            assert q_bgm["auto_routing"]["job_kind"] == "bgm"
            assert q_bgm["auto_routing"]["provider_key"] == "ace_step_1_5"
            r_bgm_g = client.post("/api/bgm/generate", json={"quote_id": q_bgm["quote_id"]})
            assert r_bgm_g.status_code == 200, r_bgm_g.text
            assert r_bgm_g.json()["result"]["succeeded_count"] == 1

    # 5. Modal worker includes CLAP 512D `/embed/audio` endpoint and parses cleanly
    modal_src = Path("deploy/modal_worker.py").read_text(encoding="utf-8")
    ast.parse(modal_src)
    assert "/embed/audio" in modal_src
    assert '"embed_audio"' in modal_src
    assert "clap_htsat_512d" in modal_src


def _make_minimal_docx(paragraphs: list[str]) -> bytes:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    return buf.getvalue()


def _make_minimal_pptx(slides: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for idx, text in enumerate(slides, 1):
            xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
                "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", xml.encode("utf-8"))
    return buf.getvalue()


def test_6_gdd_upload_docx_pptx_gemini_analysis_and_web_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    monkeypatch.setattr("soundforge.core.gdd.load_dotenv_file", lambda *a, **kw: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # 1. Extract text cleanly from .docx, .pptx, and Korean CP949 .txt
    docx_bytes = _make_minimal_docx(
        ["프로젝트 검혼 — 동양 무협 다크 액션 RPG", "핵심 전투: 철검 패링, 대나무 숲 결투"]
    )
    pptx_bytes = _make_minimal_pptx(
        ["Art Direction: Realistic 3D Eastern Wuxia", "Target Platform: PC Steam"]
    )
    assert "동양 무협" in extract_text_from_gdd_bytes("gdd.docx", docx_bytes)
    assert "Eastern Wuxia" in extract_text_from_gdd_bytes("pitch.pptx", pptx_bytes)
    cp949_bytes = "고딕 호러 미스터리 오르골 공포 게임".encode("cp949")
    assert "고딕 호러" in extract_text_from_gdd_bytes("notes.txt", cp949_bytes)

    # 2. Web Studio GDD upload/list/delete + offline heuristic analysis E2E
    proj = tmp_path / "GddWebGame"
    SoundForgeService.init_project(proj)
    web_app = create_web_app(proj)
    with TestClient(web_app) as client:
        html = client.get("/").text
        assert "gddDropZone" in html
        assert "uploadGddFiles" in html

        r_up1 = client.post(
            "/api/profile/docs",
            files={
                "file": (
                    "게임기획서.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert r_up1.status_code == 200, r_up1.text
        doc1 = r_up1.json()["doc"]
        assert doc1["filename"] == "게임기획서.docx"
        assert doc1["char_count"] > 20

        r_up2 = client.post(
            "/api/profile/docs",
            files={"file": ("pitch.pptx", pptx_bytes, "application/octet-stream")},
        )
        assert r_up2.status_code == 200
        assert len(r_up2.json()["docs"]) == 2

        r_an = client.post(
            "/api/profile/analyze",
            json={"user_description": "", "apply_to_bible": True},
        )
        assert r_an.status_code == 200, r_an.text
        prof = r_an.json()
        assert prof["setting_era"] == "eastern_historical"
        assert prof["analysis_backend"] == "local_heuristic"
        assert "게임기획서.docx" in prof["analyzed_docs"]
        assert prof["mood_summary_ko"] != ""

        r_del = client.delete(f"/api/profile/docs/{doc1['doc_id']}")
        assert r_del.status_code == 200
        assert len(r_del.json()["docs"]) == 1

    # 3. Deep Gemini Audio Director GDD analysis with MockTransport -> auto-applies to Audio Bible
    monkeypatch.setenv("GEMINI_API_KEY", "test-gdd-key")

    def _gemini_gdd_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "primary_genre": "eastern_wuxia",
                                            "sub_genres": ["action_rpg"],
                                            "setting_era": "eastern_historical",
                                            "art_style": "realistic_3d",
                                            "target_platform": "pc_console",
                                            "mood_summary_ko": (
                                                "고요한 대나무 숲 속 묵직한 철검 패링과 "
                                                "국악기 여운이 어우러진 무협 액션입니다."
                                            ),
                                            "tone_keywords": [
                                                "gritty",
                                                "restrained",
                                                "organic",
                                                "tense",
                                            ],
                                            "materials_and_instruments": [
                                                "forged iron",
                                                "bamboo",
                                                "guqin",
                                                "taiko",
                                            ],
                                            "attack_and_reverb_notes": (
                                                "crisp steel onset, controlled courtyard room"
                                            ),
                                            "evidence": [
                                                "핵심 키워드: 철검 패링 · 대나무 숲 결투"
                                            ],
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    svc = SoundForgeService.open(proj)
    svc.upload_game_doc("세계관기획서.md", "# 검혼\n고요한 대나무 숲의 무협 액션".encode())
    with httpx.Client(transport=httpx.MockTransport(_gemini_gdd_handler)) as mock_llm:
        gp = svc.analyze_game_profile(apply_to_bible=True, llm_http_client=mock_llm)
        assert gp.analysis_backend == "gemini"
        assert "대나무 숲" in gp.mood_summary_ko
        assert gp.confidence >= 0.88
        bible = svc.get_audio_bible()
        assert "forged iron" in bible.materials_and_instruments
        assert "restrained" in bible.tone_keywords
        assert "controlled courtyard room" in bible.attack_and_reverb_notes
