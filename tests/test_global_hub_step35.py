"""Step 3.5 Global Preference Hub tests: anti-poisoning contributor thresholds, per-user caps,
ETag snapshots, and multi-user collective intelligence cold-start boost E2E."""

from __future__ import annotations

import io
import uuid
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from soundforge.core.service import SoundForgeService
from soundforge.core.sync import sync_with_hub
from soundforge.hub.importer import merge_telemetry_into_hub, push_telemetry_to_hub
from soundforge.hub.server import create_hub_app
from soundforge.providers.base import (
    BaseAudioProvider,
    GeneratedAudioArtifact,
    ProviderCapabilities,
    QuoteResult,
)
from soundforge.web.server import create_web_app


def _wav(freq_hz: float, *, noise: float = 0.0, seed: int = 1) -> bytes:
    sr = 48000
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * 0.5), dtype=np.float64) / sr
    sig = 0.6 * np.sin(2.0 * np.pi * freq_hz * t) * np.exp(-t * 4.0)
    if noise > 0:
        sig += noise * rng.normal(0.0, 1.0, size=t.size)
    sig = np.clip(sig, -0.85, 0.85)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _WarmVsHarshProvider(BaseAudioProvider):
    """Generates alternating warm organic (odd) and harsh noisy (even) candidates."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_id="local_worker",
            model_id="soundforge/mock-hub-sfx",
            modalities=("sfx",),
            max_duration_sec=10.0,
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
        self.calls += 1
        if self.calls % 2 == 1:
            data = _wav(210.0 + self.calls * 10.0, seed=self.calls)
        else:
            data = _wav(5100.0 + self.calls * 90.0, noise=0.38, seed=self.calls)
        return GeneratedAudioArtifact(
            audio_bytes=data,
            codec_ext=".wav",
            mime_type="audio/wav",
            seed=seed,
            actual_cost_usd=0.0,
        )


def test_1_hub_anti_poisoning_contributor_threshold_and_payload_guard(tmp_path: Path) -> None:
    hub_app = create_hub_app(
        tmp_path / "hub.sqlite",
        min_unique_contributors=3,
        per_user_cap=5,
        auto_rebuild_on_ingest=False,
    )
    with TestClient(hub_app, base_url="http://hub.local") as client:
        # 1. Oversized payload (e.g. raw audio attempt) is rejected with 400
        r_big = client.post(
            "/hub/v1/events",
            json={
                "install_hash": "spammer_hash_0001",
                "events": [
                    {
                        "id": "big1",
                        "event_type": "review_signal",
                        "payload": {"blob": "A" * 20000},
                    }
                ],
            },
        )
        assert r_big.status_code == 400

        # 2. Single spammer submits 10 identical 'too_harsh' events -> MUST NOT promote globally!
        spam_events = [
            {
                "id": f"spam_{i}",
                "event_type": "review_signal",
                "payload": {
                    "status": "rejected",
                    "tags": ["too_harsh"],
                    "modality": "sfx",
                    "genre": "wuxia",
                    "provider_id": "local_worker",
                },
            }
            for i in range(10)
        ]
        r_spam = client.post(
            "/hub/v1/events",
            json={"install_hash": "spammer_hash_0001", "events": spam_events},
        )
        assert r_spam.status_code == 200
        r_reb = client.post("/hub/v1/rebuild")
        assert r_reb.status_code == 200
        assert r_reb.json()["rules_count"] == 0

        # 3. Two more distinct users corroborate -> reaches 3 unique contributors -> promotes!
        for uid in ("user_hash_0002", "user_hash_0003"):
            r_u = client.post(
                "/hub/v1/events",
                json={
                    "install_hash": uid,
                    "events": [
                        {
                            "id": f"ev_{uid}",
                            "event_type": "review_signal",
                            "payload": {
                                "status": "rejected",
                                "tags": ["too_harsh"],
                                "modality": "sfx",
                                "genre": "wuxia",
                                "provider_id": "local_worker",
                            },
                        }
                    ],
                },
            )
            assert r_u.status_code == 200

        r_reb2 = client.post("/hub/v1/rebuild")
        assert r_reb2.status_code == 200
        assert r_reb2.json()["rules_count"] >= 2

        r_priors = client.get("/hub/v1/priors")
        assert r_priors.status_code == 200
        etag = r_priors.headers["ETag"]
        assert any(
            r["value"] == "warm smooth highs, controlled transient"
            for r in r_priors.json()["rules"]
        )

        # Conditional GET with matching ETag returns 304 Not Modified
        r_304 = client.get("/hub/v1/priors", headers={"If-None-Match": etag})
        assert r_304.status_code == 304


def test_2_multi_user_collective_intelligence_boosts_brand_new_user_cold_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub_app = create_hub_app(
        tmp_path / "collective_hub.sqlite",
        min_unique_contributors=3,
        auto_rebuild_on_ingest=True,
    )
    with TestClient(hub_app, base_url="http://hub.local") as hub_client:
        # Three distinct developers (A, B, C) work on Eastern Wuxia games and prefer warm over harsh
        for user_idx in range(1, 4):
            user_home = tmp_path / f"home_user_{user_idx}"
            user_proj = tmp_path / f"WuxiaGame_{user_idx}"
            SoundForgeService.init_project(user_proj, genre="Eastern Wuxia Action RPG")
            svc = SoundForgeService.open(user_proj)
            svc.analyze_game_profile(user_description="realistic 3D eastern wuxia sword combat RPG")
            svc.update_hub_config(hub_url="http://hub.local", share_anonymous_signals=True)

            prov = _WarmVsHarshProvider()
            for batch in range(2):
                q = svc.estimate_sfx(
                    prompt="iron sword parry",
                    set_slug=f"parry_{batch}",
                    count=2,
                    duration_sec=0.5,
                    provider_instance=prov,
                )
                j = svc.generate_sfx(quote_id=q["quote_id"], provider_instance=prov)
                c_warm, c_harsh = j.result["candidates"]
                v_warm = c_warm["derived_version_id"] or c_warm["raw_version_id"]
                v_harsh = c_harsh["derived_version_id"] or c_harsh["raw_version_id"]

                svc.review_version(v_warm, approve=True, tags=["great_texture"], home_dir=user_home)
                svc.review_version(
                    v_harsh,
                    approve=False,
                    tags=["too_synthetic", "artifact_noisy"],
                    home_dir=user_home,
                )

            sync_res = svc.sync_hub(home_dir=user_home, http_client=hub_client)
            assert sync_res["status"] == "ok"
            assert sync_res["pushed_count"] > 0

        # Check Hub health & snapshot contents
        h = hub_client.get("/hub/v1/health").json()
        assert h["total_contributors"] == 3
        priors = hub_client.get("/hub/v1/priors").json()
        assert "acoustic_32d_v1" in priors["quality_weights"]
        assert len(priors["style_buckets"]) >= 1
        assert len(priors["rules"]) >= 2

        # Brand-new User D (0 local reviews, 0 local pairs!) joins & syncs Global Priors
        home_d = tmp_path / "home_user_D"
        monkeypatch.setenv("SOUNDFORGE_HOME", str(home_d))
        proj_d = tmp_path / "BrandNewWuxiaGame"
        SoundForgeService.init_project(proj_d, genre="Eastern Wuxia Action RPG")
        svc_d = SoundForgeService.open(proj_d)
        prof_d = svc_d.analyze_game_profile(
            user_description="realistic 3D eastern wuxia sword combat RPG"
        )
        svc_d.update_hub_config(hub_url="http://hub.local")

        sync_d = svc_d.sync_hub(home_dir=home_d, http_client=hub_client)
        assert sync_d["priors_updated"] is True
        assert svc_d.get_preferences().total_reviews == 0

        # 1. Cold-start User D immediately benefits from Global Priors in prompt compilation!
        prov_d = _WarmVsHarshProvider()
        q_d = svc_d.estimate_sfx(
            prompt="heavy steel blade parry",
            set_slug="new_parry",
            count=2,
            duration_sec=0.5,
            oversample_factor=2,
            provider_instance=prov_d,
        )
        assert len(q_d["adaptation_trace"]["global_rules_applied"]) >= 1
        assert "organic natural foley recording" in q_d["compiled_prompt"]
        assert q_d["negative_prompt"] is not None

        # 2. Cold-start Best-of-N generation immediately uses Global Quality + Style Taste vectors!
        j_d = svc_d.generate_sfx(quote_id=q_d["quote_id"], provider_instance=prov_d)
        breakdowns = j_d.result["ranking_breakdowns"]
        assert len(breakdowns) == 4
        rank1 = next(b for b in breakdowns if b["rank"] == 1)
        assert rank1["quality_score"] is not None
        assert rank1["taste_score"] is not None
        # Warm candidate (odd index 1 or 3) ranked #1 thanks to collective community intelligence!
        assert rank1["index"] in (1, 3)

        # 3. Live Hub /recommend endpoint returns matching community priors
        r_live = hub_client.post(
            "/hub/v1/recommend",
            json={
                "style_bucket_key": prof_d.style_bucket_key,
                "genre": "eastern wuxia",
                "modality": "sfx",
            },
        )
        assert r_live.status_code == 200
        assert len(r_live.json()["rules"]) >= 1


def test_3_sync_with_hub_auto_drains_multiple_batches(tmp_path: Path) -> None:
    hub_app = create_hub_app(
        tmp_path / "drain_hub.sqlite",
        min_unique_contributors=1,
        auto_rebuild_on_ingest=False,
    )
    proj = tmp_path / "DrainProj"
    home = tmp_path / "home_drain"
    SoundForgeService.init_project(proj, genre="Sci-Fi")
    svc = SoundForgeService.open(proj)
    svc.update_hub_config(hub_url="http://hub.local", share_anonymous_signals=True)

    # Enqueue 12 offline events and drain with batch_size=5 -> should upload all 12 in 1 call
    for i in range(12):
        svc.store.enqueue_sync_event(
            "review_signal",
            {
                "status": "rejected",
                "tags": ["too_harsh"],
                "modality": "sfx",
                "genre": "sci-fi",
                "provider_id": "local_worker",
                "seq": i,
            },
        )
    assert svc.store.count_pending_sync_events() == 12

    with TestClient(hub_app, base_url="http://hub.local") as hub_client:
        res = sync_with_hub(
            svc.store,
            svc.get_config(),
            home_dir=home,
            http_client=hub_client,
            batch_size=5,
        )
        assert res["status"] == "ok"
        assert res["pushed_count"] == 12
        assert res["pending_count"] == 0
        health = hub_client.get("/hub/v1/health").json()
        assert health["total_events"] == 12


def test_4_offline_telemetry_export_mixed_folder_merge_and_priors_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    collect_dir = tmp_path / "collected_team_data"
    collect_dir.mkdir()
    # Add an unrelated JSON file to confirm graceful skipping
    (collect_dir / "notes.json").write_text('{"memo": "unrelated"}', encoding="utf-8")

    # Teammate A works completely offline (no hub_url) and exports portable .json bundle
    home_a = tmp_path / "home_A"
    proj_a = tmp_path / "GameA"
    SoundForgeService.init_project(proj_a, genre="Eastern Wuxia")
    svc_a = SoundForgeService.open(proj_a)
    prov_a = _WarmVsHarshProvider()
    q_a = svc_a.estimate_sfx(
        prompt="iron sword parry",
        set_slug="parry_a",
        count=2,
        duration_sec=0.5,
        provider_instance=prov_a,
    )
    j_a = svc_a.generate_sfx(quote_id=q_a["quote_id"], provider_instance=prov_a)
    va_w = (
        j_a.result["candidates"][0]["derived_version_id"]
        or j_a.result["candidates"][0]["raw_version_id"]
    )
    va_h = (
        j_a.result["candidates"][1]["derived_version_id"]
        or j_a.result["candidates"][1]["raw_version_id"]
    )
    svc_a.review_version(va_w, approve=True, note="SECRET_NOTE_A", home_dir=home_a)
    svc_a.review_version(
        va_h,
        approve=False,
        note="PRIVATE_IP_SECRET",
        tags=["too_synthetic", "too_harsh"],
        home_dir=home_a,
    )
    bundle_path = collect_dir / "teammate_a.json"
    bundle = svc_a.export_telemetry_bundle(out_path=bundle_path, home_dir=home_a)
    assert bundle["bundle_format"] == "soundforge_telemetry_v1"
    assert bundle["event_count"] >= 2
    raw_bundle_text = bundle_path.read_text(encoding="utf-8")
    assert "SECRET_NOTE_A" not in raw_bundle_text
    assert "PRIVATE_IP_SECRET" not in raw_bundle_text

    # Teammate B works completely offline and simply hands over `.sound-agent/state.sqlite`
    home_b = tmp_path / "home_B"
    proj_b = tmp_path / "GameB"
    SoundForgeService.init_project(proj_b, genre="Eastern Wuxia")
    svc_b = SoundForgeService.open(proj_b)
    prov_b = _WarmVsHarshProvider()
    q_b = svc_b.estimate_sfx(
        prompt="heavy blade clash",
        set_slug="parry_b",
        count=2,
        duration_sec=0.5,
        provider_instance=prov_b,
    )
    j_b = svc_b.generate_sfx(quote_id=q_b["quote_id"], provider_instance=prov_b)
    vb_w = (
        j_b.result["candidates"][0]["derived_version_id"]
        or j_b.result["candidates"][0]["raw_version_id"]
    )
    vb_h = (
        j_b.result["candidates"][1]["derived_version_id"]
        or j_b.result["candidates"][1]["raw_version_id"]
    )
    svc_b.review_version(vb_w, approve=True, home_dir=home_b)
    svc_b.review_version(vb_h, approve=False, tags=["too_synthetic", "too_harsh"], home_dir=home_b)
    # Copy teammate B's raw state.sqlite into the mixed collection folder
    b_sqlite_copy = collect_dir / "teammate_b_state.sqlite"
    b_sqlite_copy.write_bytes(svc_b.paths.db.read_bytes())

    # Team lead merges the whole folder into a local `hub.sqlite` + exports offline priors JSON
    merged_db = tmp_path / "merged_hub.sqlite"
    priors_out = tmp_path / "priors_latest.json"
    merge_res = merge_telemetry_into_hub(
        [collect_dir],
        target_db=merged_db,
        min_unique_contributors=2,
        export_priors_path=priors_out,
    )
    assert len(merge_res["processed_files"]) == 2
    assert len(merge_res["skipped_files"]) == 1
    assert merge_res["db_total_contributors"] == 2
    assert merge_res["accepted"] >= 4
    assert merge_res["snapshot"] is not None
    assert merge_res["snapshot"]["rules_count"] >= 2
    assert priors_out.is_file()

    # Re-running merge on the exact same folder must be 100% idempotent (0 new accepted)
    merge_again = merge_telemetry_into_hub(
        [collect_dir],
        target_db=merged_db,
        min_unique_contributors=2,
    )
    assert merge_again["accepted"] == 0
    assert merge_again["duplicates"] == merge_res["accepted"]

    # Teammate C (brand new, offline) imports `priors_latest.json` and immediately gets rules!
    home_c = tmp_path / "home_C"
    monkeypatch.setenv("SOUNDFORGE_HOME", str(home_c))
    proj_c = tmp_path / "GameC"
    SoundForgeService.init_project(proj_c, genre="Eastern Wuxia")
    svc_c = SoundForgeService.open(proj_c)
    imp_res = svc_c.import_global_priors(priors_out, home_dir=home_c)
    assert imp_res["total_contributors"] == 2
    assert imp_res["rule_count"] >= 2
    q_c = svc_c.estimate_sfx(
        prompt="steel sword impact",
        set_slug="parry_c",
        count=1,
        duration_sec=0.5,
        provider_instance=_WarmVsHarshProvider(),
    )
    assert len(q_c["adaptation_trace"]["global_rules_applied"]) >= 1
    assert "organic natural foley recording" in q_c["compiled_prompt"]


def test_5_push_merged_hub_sqlite_to_remote_hub_and_web_api_endpoints(tmp_path: Path) -> None:
    # Seed a local project and test Web Studio export-telemetry & import-priors endpoints
    proj = tmp_path / "WebTeammate"
    SoundForgeService.init_project(proj, genre="Fantasy RPG")
    svc = SoundForgeService.open(proj)
    svc.store.enqueue_sync_event(
        "review_signal",
        {
            "install_hash": "web_user_alpha_0001",
            "status": "rejected",
            "tags": ["too_synthetic"],
            "modality": "sfx",
            "genre": "fantasy",
            "provider_id": "local_worker",
        },
    )

    web_app = create_web_app(proj)
    with TestClient(web_app) as web_client:
        r_exp = web_client.get("/api/preferences/export-telemetry")
        assert r_exp.status_code == 200
        assert "attachment; filename=" in r_exp.headers.get("content-disposition", "")
        exported_json = r_exp.json()
        assert exported_json["bundle_format"] == "soundforge_telemetry_v1"
        assert exported_json["event_count"] == 1

    # Merge exported bundle + second contributor JSON into a local `hub.sqlite`
    src_dir = tmp_path / "to_upload"
    src_dir.mkdir()
    (src_dir / "user1.json").write_text(r_exp.text, encoding="utf-8")
    (src_dir / "user2.json").write_text(
        """
        {
          "bundle_format": "soundforge_telemetry_v1",
          "install_hash": "web_user_beta_0002",
          "events": [
            {
              "id": "out_beta_1",
              "event_type": "review_signal",
              "payload": {
                "install_hash": "web_user_beta_0002",
                "status": "rejected",
                "tags": ["too_synthetic"],
                "modality": "sfx",
                "genre": "fantasy",
                "provider_id": "local_worker"
              }
            }
          ]
        }
        """,
        encoding="utf-8",
    )
    local_hub_db = tmp_path / "local_merged_hub.sqlite"
    priors_file = tmp_path / "merged_priors.json"
    merge_telemetry_into_hub(
        [src_dir],
        target_db=local_hub_db,
        min_unique_contributors=2,
        export_priors_path=priors_file,
    )

    # Later, spin up a brand-new Remote Cloud Hub and push the merged `hub.sqlite` directly into it!
    remote_hub_app = create_hub_app(
        tmp_path / "cloud_hub.sqlite",
        min_unique_contributors=2,
        auto_rebuild_on_ingest=True,
    )
    with TestClient(remote_hub_app, base_url="http://cloud-hub.local") as remote_client:
        push_res = push_telemetry_to_hub(
            [local_hub_db],
            hub_url="http://cloud-hub.local",
            http_client=remote_client,
        )
        assert push_res["status"] == "ok"
        assert push_res["contributors_in_sources"] == 2
        assert push_res["accepted"] == 2
        assert push_res["duplicates"] == 0

        # Pushing a second time is idempotent
        push_res2 = push_telemetry_to_hub(
            [local_hub_db],
            hub_url="http://cloud-hub.local",
            http_client=remote_client,
        )
        assert push_res2["accepted"] == 0
        assert push_res2["duplicates"] == 2

        remote_health = remote_client.get("/hub/v1/health").json()
        assert remote_health["total_contributors"] == 2
        remote_priors = remote_client.get("/hub/v1/priors").json()
        assert len(remote_priors["rules"]) >= 2

    # Also verify Web Studio POST /api/preferences/import-priors accepts the offline priors JSON
    with TestClient(web_app) as web_client:
        r_imp = web_client.post(
            "/api/preferences/import-priors",
            files={"file": ("priors_latest.json", priors_file.read_bytes(), "application/json")},
        )
        assert r_imp.status_code == 200
        assert r_imp.json()["total_contributors"] == 2
        assert r_imp.json()["rule_count"] >= 2
