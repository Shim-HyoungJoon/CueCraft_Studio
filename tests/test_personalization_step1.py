"""Step 1 personalization tests: 1-click tags, implicit sibling pairs, Co-Winner guard,
DSP edit habits, adaptive prompt/recipe compilation, Hub outbox privacy, and Web/MCP/CLI."""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import uuid
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from soundforge.cli import app as cli_app
from soundforge.core.models import ProcessOptions
from soundforge.core.service import SoundForgeService
from soundforge.core.storage import StateStore
from soundforge.core.sync import load_cached_global_priors, scrub_prompt_for_hub
from soundforge.mcp_server.server import create_mcp_server
from soundforge.providers.base import (
    BaseAudioProvider,
    GeneratedAudioArtifact,
    ProviderCapabilities,
    QuoteResult,
)
from soundforge.web.server import create_web_app


def _make_wav_bytes(freq_hz: float = 520.0, duration_sec: float = 0.8) -> bytes:
    sr = 48000
    t = np.arange(int(sr * duration_sec), dtype=np.float64) / sr
    wave = 0.65 * np.sin(2.0 * np.pi * freq_hz * t) * np.exp(-t * 4.5)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _RecordingMockSfxProvider(BaseAudioProvider):
    """In-memory SFX provider recording prompts and negative_prompts cleanly without sockets."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_id="local_worker",
            model_id="soundforge/mock-sfx-step1",
            modalities=("sfx", "ambience"),
            max_duration_sec=15.0,
            supports_batch=True,
            supports_reference=False,
            default_output_codec="wav",
            license_id="MIT",
            commercial_cleared=True,
            terms_url="https://opensource.org/license/mit",
        )

    def estimate(self, *, duration_sec: float, count: int) -> QuoteResult:
        return QuoteResult(
            quote_id=f"qt_{uuid.uuid4().hex[:10]}",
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
        idx = len(self.calls) + 1
        self.calls.append(
            {
                "prompt": prompt,
                "duration_sec": duration_sec,
                "seed": seed,
                "negative_prompt": negative_prompt,
            }
        )
        return GeneratedAudioArtifact(
            audio_bytes=_make_wav_bytes(freq_hz=360.0 + idx * 80.0, duration_sec=duration_sec),
            codec_ext=".wav",
            mime_type="audio/wav",
            seed=seed,
            actual_cost_usd=0.0,
        )


def test_1_sqlite_v3_to_v4_migration(tmp_path: Path) -> None:
    legacy_db = tmp_path / "v3.sqlite"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (1, '2026-12-01T00:00:00+00:00');
        INSERT INTO schema_migrations VALUES (2, '2026-12-02T00:00:00+00:00');
        INSERT INTO schema_migrations VALUES (3, '2026-12-03T00:00:00+00:00');
        CREATE TABLE versions (
            id TEXT PRIMARY KEY,
            asset_id TEXT NOT NULL,
            parent_version_id TEXT,
            seq_num INTEGER NOT NULL,
            kind TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            codec TEXT NOT NULL,
            channels INTEGER NOT NULL,
            sample_rate INTEGER NOT NULL,
            bit_depth INTEGER,
            duration_ms INTEGER NOT NULL,
            preset_id TEXT,
            preset_revision TEXT,
            bible_revision TEXT,
            prompt TEXT,
            provider_id TEXT NOT NULL,
            model_id TEXT,
            license_id TEXT NOT NULL,
            commercial_cleared INTEGER NOT NULL,
            terms_url TEXT,
            terms_checked_at TEXT,
            edit_params_json TEXT NOT NULL DEFAULT '{}',
            review_status TEXT NOT NULL DEFAULT 'unreviewed',
            review_note TEXT NOT NULL DEFAULT '',
            reviewed_at TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE review_events (
            id TEXT PRIMARY KEY,
            version_id TEXT NOT NULL,
            status TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            warnings_at_review_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    StateStore(legacy_db).initialize()
    conn = sqlite3.connect(str(legacy_db))
    ver_cols = {row[1] for row in conn.execute("PRAGMA table_info(versions)").fetchall()}
    rev_cols = {row[1] for row in conn.execute("PRAGMA table_info(review_events)").fetchall()}
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    mig_vers = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    conn.close()

    assert {"candidate_group_id", "sound_category"}.issubset(ver_cols)
    assert "tags_json" in rev_cols
    assert {"preference_pairs", "edit_habit_events", "sync_outbox"}.issubset(tables)
    assert {1, 2, 3, 4}.issubset(mig_vers)


def test_2_implicit_sibling_pairs_upgrade_and_cowinner_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    project_root = tmp_path / "WuxiaCombat"
    SoundForgeService.init_project(project_root, genre="Dark Wuxia Action RPG")
    svc = SoundForgeService.open(project_root)

    # preferences.yaml is created and Git-trackable (not ignored in .gitignore)
    assert svc.paths.preferences.is_file()
    gitignore = (project_root / ".gitignore").read_text(encoding="utf-8")
    assert "preferences.yaml" not in gitignore

    provider = _RecordingMockSfxProvider()
    quote = svc.estimate_sfx(
        prompt="heavy iron sword parry, metallic clash",
        set_slug="iron_parry",
        count=3,
        duration_sec=0.8,
        preset_id="unity_3d_sfx",
        provider_instance=provider,
    )
    job = svc.generate_sfx(quote_id=quote["quote_id"], provider_instance=provider)
    cands = job.result["candidates"]
    v1 = cands[0]["derived_version_id"] or cands[0]["raw_version_id"]
    v2 = cands[1]["derived_version_id"] or cands[1]["raw_version_id"]
    v3 = cands[2]["derived_version_id"] or cands[2]["raw_version_id"]

    # Step A: Approve candidate #2 -> creates 2 implicit_sibling pairs (02 > 01, 02 > 03)
    _, _, learn1 = svc.review_version_with_learning(
        v2, approve=True, note="Strong iron texture", tags=["great_texture"]
    )
    assert len(learn1["created_pair_ids"]) == 2
    pairs = svc.store.list_preference_pairs(active_only=True)
    assert len(pairs) == 2
    assert all(p.source == "implicit_sibling" and p.weight == pytest.approx(0.4) for p in pairs)
    assert all("duration_ms_diff" in p.qa_diff for p in pairs)

    # Step B: Reject #1 with tags -> upgrades (02 > 01) to explicit_reject (weight 1.0)
    svc.review_version_with_learning(
        v1, approve=False, note="Too synthetic", tags=["too_synthetic", "tail_too_long"]
    )
    pairs_after_reject = svc.store.list_preference_pairs(active_only=True)
    assert len(pairs_after_reject) == 2
    pair_01 = next(p for p in pairs_after_reject if p.loser_version_id == v1)
    assert pair_01.source == "explicit_reject"
    assert pair_01.weight == pytest.approx(1.0)
    assert set(pair_01.loser_tags) == {"too_synthetic", "tail_too_long"}

    # Step C: Co-Winner guard! Approve candidate #3 too -> invalidates implicit pair (02 > 03)
    _, _, learn3 = svc.review_version_with_learning(v3, approve=True, note="Also good variation")
    assert len(learn3["invalidated_pair_ids"]) == 1
    active_pairs = svc.store.list_preference_pairs(active_only=True)
    # Only explicit_reject pairs where v1 lost (02 > 01, 03 > 01) should remain active!
    assert all(p.loser_version_id == v1 for p in active_pairs)
    assert all(p.source == "explicit_reject" for p in active_pairs)

    # Unknown tag raises ValueError clearly
    with pytest.raises(ValueError, match="Unknown feedback tag"):
        svc.review_version(v1, approve=False, tags=["nonexistent_tag"])


def test_3_tag_threshold_adaptive_prompt_recipe_toggle_promote_and_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    project_root = tmp_path / "AdaptiveGame"
    SoundForgeService.init_project(project_root, genre="Dark Fantasy RPG")
    svc = SoundForgeService.open(project_root)
    provider = _RecordingMockSfxProvider()

    # Create 2 candidates to reject with the same tags twice (hitting evidence_count >= 2)
    q0 = svc.estimate_sfx(
        prompt="iron sword slash",
        set_slug="slash",
        count=2,
        duration_sec=0.8,
        provider_instance=provider,
    )
    j0 = svc.generate_sfx(quote_id=q0["quote_id"], provider_instance=provider)
    c0, c1 = j0.result["candidates"]
    v0 = c0["derived_version_id"] or c0["raw_version_id"]
    v1 = c1["derived_version_id"] or c1["raw_version_id"]

    # After 1st rejection: below threshold (2), no automatic rule activated yet
    svc.review_version_with_learning(v0, approve=False, tags=["too_synthetic", "tail_too_long"])
    q1 = svc.estimate_sfx(
        prompt="heavy axe swing",
        set_slug="axe",
        count=1,
        duration_sec=0.8,
        provider_instance=provider,
    )
    assert q1["adaptation_trace"]["local_rules_applied"] == []
    assert q1["negative_prompt"] is None

    # After 2nd rejection with same tags: rules auto-activate transparently!
    svc.review_version_with_learning(v1, approve=False, tags=["too_synthetic", "tail_too_long"])
    prefs = svc.get_preferences()
    rule_ids = {r.rule_id for r in prefs.learned_rules if r.enabled}
    assert "pos:sfx:too_synthetic" in rule_ids
    assert "neg:sfx:too_synthetic" in rule_ids
    assert "recipe:sfx:tail_too_long" in rule_ids

    q2 = svc.estimate_sfx(
        prompt="heavy axe swing",
        set_slug="axe_adapted",
        count=1,
        duration_sec=0.8,
        provider_instance=provider,
    )
    assert "learned_style:" in q2["compiled_prompt"]
    assert "organic natural foley recording" in q2["compiled_prompt"]
    assert q2["negative_prompt"] is not None
    assert "synthetic" in q2["negative_prompt"]
    assert len(q2["adaptation_trace"]["local_rules_applied"]) >= 2

    # Executing q2 forwards negative_prompt cleanly to the provider
    svc.generate_sfx(quote_id=q2["quote_id"], provider_instance=provider)
    assert provider.calls[-1]["negative_prompt"] == q2["negative_prompt"]

    # 1-click disable persists across subsequent rebuilds
    svc.toggle_preference_rule("pos:sfx:too_synthetic", enabled=False)
    svc.rebuild_preferences()
    q3 = svc.estimate_sfx(
        prompt="steel shield clang",
        set_slug="shield",
        count=1,
        duration_sec=0.8,
        provider_instance=provider,
    )
    assert "organic natural foley recording" not in q3["compiled_prompt"]
    assert "pos:sfx:too_synthetic" in q3["adaptation_trace"]["disabled_rule_ids"]

    # Promote a rule into Git-tracked Audio Bible
    promo = svc.promote_preference_rule_to_bible("pos:sfx:tail_too_long")
    assert "short tight dry tail, minimal reverb" in promo["audio_bible"]["tone_keywords"]
    assert promo["audio_bible"]["revision"] >= 2

    # Reset active rules disables all learned rules immediately
    svc.reset_preferences(clear_history=False)
    q4 = svc.estimate_sfx(
        prompt="dagger slash",
        set_slug="dagger",
        count=1,
        duration_sec=0.8,
        provider_instance=provider,
    )
    assert q4["adaptation_trace"]["local_rules_applied"] == []


def test_4_dsp_edit_habit_mining_ignores_auto_conversion_and_learns_user_trims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    project_root = tmp_path / "HabitGame"
    SoundForgeService.init_project(project_root)
    svc = SoundForgeService.open(project_root)

    # Ingest 3 raw 1.0s clips, trim each to 0.45s + apply lowpass 6000Hz, and approve
    for i in range(1, 4):
        wav_p = tmp_path / f"raw_{i}.wav"
        wav_p.write_bytes(_make_wav_bytes(freq_hz=450.0 + i * 50, duration_sec=1.0))
        raw_v, _ = svc.ingest_audio(
            wav_p,
            set_slug="hits",
            asset_slug=f"hit_{i:02d}",
            role="sfx_3d",
            preset_id="unity_3d_sfx",
            prompt="sword slash",
        )
        edited_v, _ = svc.process_audio(
            raw_v.id,
            ProcessOptions(
                start_ms=0.0,
                end_ms=450.0,
                fade_out_ms=20.0,
                lowpass_hz=6000.0,
                preset_id="unity_3d_sfx",
            ),
        )
        svc.review_version(edited_v.id, approve=True)

    habits = svc.store.list_edit_habits()
    assert len(habits) == 3
    prefs = svc.get_preferences()
    active_ids = {r.rule_id for r in prefs.learned_rules if r.enabled}
    assert "habit:sfx:short_tail" in active_ids
    assert "habit:sfx:lowpass" in active_ids
    assert prefs.acoustic_targets["sfx"]["lowpass_hz"] == pytest.approx(6000.0)


def test_5_hub_outbox_privacy_scrubbing_and_global_prior_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sf_home = tmp_path / "sf_home"
    monkeypatch.setenv("SOUNDFORGE_HOME", str(sf_home))

    # PII/IP scrubber removes paths, emails, URLs, project names, and forbidden terms
    tokens = scrub_prompt_for_hub(
        "SecretProjectAlpha sword clash C:\\Users\\Dev\\secret.wav "
        "dev@studio.com https://x.io Elden Ring",
        project_name="SecretProjectAlpha",
        forbidden_terms=["Elden Ring"],
    )
    assert "sword" in tokens and "clash" in tokens
    assert "secretprojectalpha" not in tokens
    assert "elden" not in tokens and "ring" not in tokens
    assert not any("@" in t or "http" in t or "\\" in t for t in tokens)

    project_root = tmp_path / "SecretProjectAlpha"
    SoundForgeService.init_project(
        project_root, project_name="SecretProjectAlpha", genre="Wuxia RPG"
    )
    svc = SoundForgeService.open(project_root)

    provider = _RecordingMockSfxProvider()
    q = svc.estimate_sfx(
        prompt="iron sword clash",
        set_slug="parry",
        count=2,
        duration_sec=0.8,
        provider_instance=provider,
    )
    j = svc.generate_sfx(quote_id=q["quote_id"], provider_instance=provider)
    v0 = (
        j.result["candidates"][0]["derived_version_id"]
        or j.result["candidates"][0]["raw_version_id"]
    )

    # Free-text note contains sensitive secret -> MUST NEVER enter sync_outbox!
    svc.review_version(
        v0,
        approve=True,
        note="CONFIDENTIAL_BOSS_NAME_XYZ999 sounds great",
        tags=["great_texture"],
    )

    pending = svc.store.list_pending_sync_events()
    assert len(pending) >= 2  # preference_pair + review_signal
    serialized_all = json.dumps([p.payload for p in pending])
    assert "CONFIDENTIAL_BOSS_NAME_XYZ999" not in serialized_all
    assert "SecretProjectAlpha" not in serialized_all
    assert str(project_root) not in serialized_all

    # Mock Global Preference Hub receiving events & serving a Global Prior snapshot
    received_batches: list[dict[str, object]] = []
    mock_priors = {
        "snapshot_version": "snap_2026_12_09_v1",
        "rules": [
            {
                "rule_id": "wuxia_iron_organic",
                "scope": "sfx",
                "genre": "wuxia",
                "kind": "positive_cue",
                "value": "raw forged steel ring, crisp organic transient",
                "evidence_count": 42,
                "confidence": 0.86,
                "source_summary": "무협 액션 개발자 42건 검증 글로벌 스타일",
            }
        ],
    }

    def _hub_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/hub/v1/events" and request.method == "POST":
            received_batches.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"accepted": True})
        if request.url.path == "/hub/v1/priors" and request.method == "GET":
            if request.headers.get("If-None-Match") == '"v1-etag"':
                return httpx.Response(304)
            return httpx.Response(200, json=mock_priors, headers={"ETag": '"v1-etag"'})
        return httpx.Response(404)

    svc.update_hub_config(hub_url="https://hub.soundforge.test")
    with httpx.Client(transport=httpx.MockTransport(_hub_handler)) as mock_client:
        sync_res = svc.sync_hub(home_dir=sf_home, http_client=mock_client)
        assert sync_res["status"] == "ok"
        assert sync_res["pushed_count"] == len(pending)
        assert sync_res["pending_count"] == 0
        assert sync_res["priors_updated"] is True
        assert sync_res["snapshot_version"] == "snap_2026_12_09_v1"
        assert len(received_batches) == 1
        assert load_cached_global_priors(sf_home) is not None

        # Second sync hits 304 Not Modified cleanly
        sync_res2 = svc.sync_hub(home_dir=sf_home, http_client=mock_client)
        assert sync_res2["priors_updated"] is False

    # Global prior rule is now active in local estimate_sfx with origin='global_prior'!
    q_after = svc.estimate_sfx(
        prompt="katana block",
        set_slug="katana_block",
        count=1,
        duration_sec=0.8,
        provider_instance=provider,
    )
    assert "raw forged steel ring" in q_after["compiled_prompt"]
    assert len(q_after["adaptation_trace"]["global_rules_applied"]) == 1

    # Local 1-click override cleanly disables the global prior rule
    svc.toggle_preference_rule("global:wuxia_iron_organic", enabled=False)
    q_disabled = svc.estimate_sfx(
        prompt="katana block",
        set_slug="katana_block2",
        count=1,
        duration_sec=0.8,
        provider_instance=provider,
    )
    assert "raw forged steel ring" not in q_disabled["compiled_prompt"]


def test_6_cli_prefs_and_review_tags_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    proj = tmp_path / "CliPrefsProj"
    runner = CliRunner()

    wav_src = tmp_path / "ui_btn.wav"
    wav_src.write_bytes(_make_wav_bytes(freq_hz=880.0, duration_sec=0.5))

    assert runner.invoke(cli_app, ["init", str(proj)]).exit_code == 0
    r_ing = runner.invoke(
        cli_app,
        [
            "ingest",
            str(wav_src),
            "--set",
            "ui_btn",
            "--asset",
            "ui_btn_01",
            "--prompt",
            "ui click button",
            "--project",
            str(proj),
        ],
    )
    assert r_ing.exit_code == 0, r_ing.stdout

    r_rev = runner.invoke(
        cli_app,
        [
            "review",
            "ui_btn_01@v1",
            "--reject",
            "--tags",
            "too_harsh,too_synthetic",
            "--note",
            "CLI reject",
            "--project",
            str(proj),
        ],
    )
    assert r_rev.exit_code == 0, r_rev.stdout

    r_show = runner.invoke(cli_app, ["prefs", "show", "--project", str(proj)])
    assert r_show.exit_code == 0, r_show.stdout
    assert "too_harsh" in r_show.stdout

    r_sync = runner.invoke(cli_app, ["prefs", "sync", "--project", str(proj)])
    assert r_sync.exit_code == 0, r_sync.stdout
    assert "local_only" in r_sync.stdout


def test_7_web_and_mcp_step1_preference_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    proj = tmp_path / "WebMcpStep1"
    SoundForgeService.init_project(proj, genre="Sci-Fi Action")
    svc = SoundForgeService.open(proj)

    # Seed two SFX assets so Web/MCP can review & trigger auto-rules
    w1 = tmp_path / "laser_01.wav"
    w2 = tmp_path / "laser_02.wav"
    w1.write_bytes(_make_wav_bytes(freq_hz=660.0, duration_sec=0.5))
    w2.write_bytes(_make_wav_bytes(freq_hz=720.0, duration_sec=0.5))
    s1, _ = svc.ingest_audio(
        w1, set_slug="laser", asset_slug="laser_01", prompt="laser zap", preset_id="unity_3d_sfx"
    )
    s2, _ = svc.ingest_audio(
        w2, set_slug="laser", asset_slug="laser_02", prompt="laser zap", preset_id="unity_3d_sfx"
    )
    v1 = s1.id
    v2 = s2.id

    # Web Studio API test
    web_app = create_web_app(proj)
    with TestClient(web_app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "취향 프로필" in r_html.text
        assert "feedbackChips" in r_html.text

        r_st = client.get("/api/state")
        assert r_st.status_code == 200
        assert len(r_st.json()["feedback_tags"]) >= 12

        r1 = client.post(
            f"/api/versions/{v1}/review",
            json={"approve": False, "note": "harsh", "tags": ["too_harsh"]},
        )
        assert r1.status_code == 200, r1.text
        r2 = client.post(
            f"/api/versions/{v2}/review",
            json={"approve": False, "note": "still harsh", "tags": ["too_harsh"]},
        )
        assert r2.status_code == 200, r2.text

        r_prefs = client.get("/api/preferences")
        assert r_prefs.status_code == 200
        rules = r_prefs.json()["preferences"]["learned_rules"]
        assert any(r["rule_id"] == "pos:sfx:too_harsh" and r["enabled"] for r in rules)

        r_tog = client.patch("/api/preferences/rules/pos:sfx:too_harsh", json={"enabled": False})
        assert r_tog.status_code == 200
        assert "pos:sfx:too_harsh" in r_tog.json()["disabled_rule_ids"]

    # MCP server tool test
    async def _run_mcp() -> None:
        mcp = create_mcp_server(default_project=proj)
        tools = {t.name for t in await mcp.list_tools()}
        assert "preference_profile_manage" in tools

        def _extract(res):
            if res.structured_content is not None:
                return res.structured_content
            return json.loads(res.content[0].text)

        r_tags = await mcp.call_tool("preference_profile_manage", {"action": "tags"})
        assert not r_tags.is_error
        assert len(_extract(r_tags)["feedback_tags"]) >= 12

        r_show = await mcp.call_tool("preference_profile_manage", {"action": "show"})
        assert not r_show.is_error
        assert _extract(r_show)["preferences"]["total_reviews"] == 2

        r_enable = await mcp.call_tool(
            "preference_profile_manage",
            {"action": "toggle_rule", "rule_id": "pos:sfx:too_harsh", "enabled": True},
        )
        assert not r_enable.is_error
        assert "pos:sfx:too_harsh" not in _extract(r_enable)["disabled_rule_ids"]

    asyncio.run(_run_mcp())
