"""Step 3 tests: SQLite v5, 32D acoustic & worker CLAP embeddings, Bradley-Terry learner,
MMR diversity reranking, Best-of-N cost guard, reference anchors, and DPO JSONL export."""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from soundforge.cli import app as cli_app
from soundforge.core.embeddings import (
    ACOUSTIC_DIM,
    ACOUSTIC_MODEL_KEY,
    CLAP_MODEL_KEY,
    EmbeddingResult,
    extract_acoustic_32d_from_samples,
    l2_normalize,
    request_worker_clap_embedding,
)
from soundforge.core.models import QAReport
from soundforge.core.ranker import (
    RankableCandidate,
    fit_bradley_terry_weights,
    rank_candidates_with_mmr,
)
from soundforge.core.service import SoundForgeService
from soundforge.core.storage import StateStore
from soundforge.mcp_server.server import create_mcp_server
from soundforge.providers.base import (
    BaseAudioProvider,
    GeneratedAudioArtifact,
    ProviderCapabilities,
    QuoteResult,
)
from soundforge.web.server import create_web_app
from soundforge.worker.embedder import ClapAudioEmbedder
from soundforge.worker.server import create_worker_app


def _tone_wav_bytes(
    freq_hz: float,
    *,
    duration_sec: float = 0.6,
    noise_level: float = 0.0,
    seed: int = 1,
) -> bytes:
    sr = 48000
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * duration_sec), dtype=np.float64) / sr
    wave = 0.6 * np.sin(2.0 * np.pi * freq_hz * t) * np.exp(-t * 4.0)
    if noise_level > 0:
        wave += noise_level * rng.normal(0.0, 1.0, size=wave.shape)
    wave = np.clip(wave, -0.85, 0.85)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _AlternatingTextureProvider(BaseAudioProvider):
    """Emits alternating warm low-mid (odd) vs harsh bright noisy (even) SFX candidates."""

    def __init__(self, *, paid: bool = False, cost_per_call: float = 0.0) -> None:
        self._paid = paid
        self._cost = cost_per_call
        self.calls = 0

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_id="mock_paid_step3" if self._paid else "local_worker",
            model_id="soundforge/mock-texture-v1",
            modalities=("sfx",),
            max_duration_sec=10.0,
            supports_batch=True,
            supports_reference=False,
            default_output_codec="wav",
            license_id="MIT",
            commercial_cleared=True,
            terms_url="https://opensource.org/license/mit",
            is_paid_api=self._paid,
        )

    def estimate(self, *, duration_sec: float, count: int) -> QuoteResult:
        return QuoteResult(
            quote_id=f"qt_{uuid.uuid4().hex[:10]}",
            provider_id=self.capabilities.provider_id,
            model_id=self.capabilities.model_id,
            candidate_count=count,
            max_calls=count,
            estimated_max_usd=round(self._cost * count, 6),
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
            # Warm low-mid texture
            wav = _tone_wav_bytes(
                220.0 + self.calls * 15.0, duration_sec=duration_sec, seed=self.calls
            )
        else:
            # Harsh high-frequency noisy texture
            wav = _tone_wav_bytes(
                4800.0 + self.calls * 120.0,
                duration_sec=duration_sec,
                noise_level=0.35,
                seed=self.calls,
            )
        return GeneratedAudioArtifact(
            audio_bytes=wav,
            codec_ext=".wav",
            mime_type="audio/wav",
            seed=seed,
            actual_cost_usd=self._cost,
        )


class _MockClapEmbedder(ClapAudioEmbedder):
    """Fast deterministic 512D CLAP stub for unit-testing `/embed/audio` without ML downloads."""

    @staticmethod
    def is_available() -> bool:
        return True

    def embed_audio(self, wav_bytes: bytes, *, prompt: str | None = None) -> dict[str, Any]:
        rng = np.random.default_rng(len(wav_bytes) % 10000 + 7)
        vec = l2_normalize(rng.normal(0.0, 1.0, size=512).astype(np.float32))
        return {
            "model_key": CLAP_MODEL_KEY,
            "dim": 512,
            "audio_embedding": [round(float(x), 6) for x in vec],
            "text_alignment": 0.78 if prompt else None,
        }


def test_1_sqlite_v4_to_v5_migration_and_32d_acoustic_texture_separation(tmp_path: Path) -> None:
    db_path = tmp_path / "v4.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (4, '2026-12-08T00:00:00+00:00');
        """
    )
    conn.commit()
    conn.close()

    StateStore(db_path).initialize()
    conn = sqlite3.connect(str(db_path))
    tables = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    vers = {r[0] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    conn.close()
    assert {"audio_embeddings", "reference_anchors", "preference_models"}.issubset(tables)
    assert 5 in vers

    # Verify 32D acoustic embedding distinguishes warm low texture vs harsh bright noise
    sr = 48000
    t = np.arange(int(sr * 0.5), dtype=np.float64) / sr
    rng = np.random.default_rng(42)
    warm_a = 0.6 * np.sin(2.0 * np.pi * 180.0 * t) * np.exp(-t * 3.0)
    warm_b = 0.6 * np.sin(2.0 * np.pi * 210.0 * t) * np.exp(-t * 3.5)
    harsh = 0.5 * np.sin(2.0 * np.pi * 5200.0 * t) + 0.35 * rng.normal(0.0, 1.0, size=t.size)

    e_wa = extract_acoustic_32d_from_samples(warm_a, sr)
    e_wb = extract_acoustic_32d_from_samples(warm_b, sr)
    e_ha = extract_acoustic_32d_from_samples(harsh, sr)

    assert e_wa.dim == ACOUSTIC_DIM
    assert float(np.linalg.norm(e_wa.vector)) == pytest.approx(1.0, abs=1e-4)
    sim_same = float(np.dot(e_wa.vector, e_wb.vector))
    sim_diff = float(np.dot(e_wa.vector, e_ha.vector))
    assert sim_same > sim_diff + 0.35


def test_2_bradley_terry_pairwise_learning_and_mmr_diversity_selection(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    true_w = l2_normalize(rng.normal(0.0, 1.0, size=ACOUSTIC_DIM).astype(np.float32))

    # Build 12 clean pairwise preference differences aligned with true_w
    diffs = []
    weights = []
    for _ in range(12):
        x_pos = l2_normalize(true_w + 0.15 * rng.normal(0.0, 1.0, size=ACOUSTIC_DIM))
        x_neg = l2_normalize(-true_w + 0.15 * rng.normal(0.0, 1.0, size=ACOUSTIC_DIM))
        diffs.append(x_pos - x_neg)
        weights.append(1.0)

    learned_w, cv_acc = fit_bradley_terry_weights(
        np.stack(diffs, axis=0), np.asarray(weights, dtype=np.float64)
    )
    assert cv_acc is not None and cv_acc >= 0.85
    assert float(np.dot(l2_normalize(learned_w), true_w)) > 0.85

    # MMR diversity test: 2 nearly identical clones + 1 distinct good candidate + 1 clipped bad
    store = StateStore(tmp_path / "mmr.sqlite")
    store.initialize()
    qa_pass = QAReport(id="q1", version_id="v", verdict="pass", decode_verified=True)
    qa_clip = QAReport(
        id="q2",
        version_id="v",
        verdict="needs_review",
        decode_verified=True,
        clipping_suspected=True,
    )

    v_a = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0] + [0.0] * 28, dtype=np.float32))
    v_a_clone = l2_normalize(np.array([0.999, 0.04, 0.0, 0.0] + [0.0] * 28, dtype=np.float32))
    v_b_diverse = l2_normalize(np.array([0.0, 1.0, 0.0, 0.0] + [0.0] * 28, dtype=np.float32))
    v_bad = l2_normalize(np.array([0.0, 0.0, 1.0, 0.0] + [0.0] * 28, dtype=np.float32))

    pool = [
        RankableCandidate(
            1, qa_pass, {ACOUSTIC_MODEL_KEY: EmbeddingResult(ACOUSTIC_MODEL_KEY, 32, v_a)}
        ),
        RankableCandidate(
            2, qa_pass, {ACOUSTIC_MODEL_KEY: EmbeddingResult(ACOUSTIC_MODEL_KEY, 32, v_a_clone)}
        ),
        RankableCandidate(
            3, qa_pass, {ACOUSTIC_MODEL_KEY: EmbeddingResult(ACOUSTIC_MODEL_KEY, 32, v_b_diverse)}
        ),
        RankableCandidate(
            4, qa_clip, {ACOUSTIC_MODEL_KEY: EmbeddingResult(ACOUSTIC_MODEL_KEY, 32, v_bad)}
        ),
    ]
    selected, breakdowns = rank_candidates_with_mmr(pool, top_k=2, store=store)
    selected_ids = {c.index for c in selected}
    # Picks one clone (1 or 2) PLUS diverse clean candidate (3), skipping duplicate & clipped
    assert 3 in selected_ids
    assert 4 not in selected_ids
    assert len(breakdowns) == 4


def test_3_best_of_n_oversampling_cost_guard_and_reference_anchors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    proj = tmp_path / "BestOfNGame"
    SoundForgeService.init_project(proj, genre="Dark Fantasy RPG")
    svc = SoundForgeService.open(proj)

    # 1. Paid provider MUST reject oversampling without explicit opt-in
    paid_prov = _AlternatingTextureProvider(paid=True, cost_per_call=0.05)
    with pytest.raises(ValueError, match="allow_paid_oversample"):
        svc.estimate_sfx(
            prompt="iron sword clash",
            count=3,
            oversample_factor=2,
            provider_instance=paid_prov,
        )

    # With explicit opt-in, quote accurately prices all 6 calls upfront!
    paid_q = svc.estimate_sfx(
        prompt="iron sword clash",
        count=3,
        oversample_factor=2,
        allow_paid_oversample=True,
        provider_instance=paid_prov,
    )
    assert paid_q["max_calls"] == 6
    assert paid_q["candidate_count"] == 3
    assert paid_q["estimated_max_usd"] == pytest.approx(0.30, abs=1e-5)

    # 2. Pin a warm low-mid reference anchor -> Best-of-N (2x) selects warm anchor-like candidates!
    warm_ref = tmp_path / "golden_warm.wav"
    warm_ref.write_bytes(_tone_wav_bytes(230.0, duration_sec=0.6))
    ref_v, _ = svc.ingest_audio(
        warm_ref,
        set_slug="golden",
        asset_slug="golden_01",
        role="sfx_3d",
        preset_id="unity_3d_sfx",
        prompt="heavy iron sword clash",
    )
    anchor = svc.add_reference_anchor(ref_v.id, note="Target warm iron weight")
    assert anchor.version_id == ref_v.id

    free_prov = _AlternatingTextureProvider(paid=False, cost_per_call=0.0)
    q_free = svc.estimate_sfx(
        prompt="heavy iron sword clash",
        set_slug="ranked_parry",
        count=2,
        duration_sec=0.6,
        oversample_factor=2,
        provider_instance=free_prov,
    )
    assert q_free["max_calls"] == 4
    job = svc.generate_sfx(quote_id=q_free["quote_id"], provider_instance=free_prov)
    assert job.status == "succeeded"
    assert free_prov.calls == 4
    assert job.result["succeeded_count"] == 2
    assert job.result["archived_candidates_count"] == 2
    breakdowns = job.result["ranking_breakdowns"]
    assert len(breakdowns) == 4
    selected_b = [b for b in breakdowns if b["selected"]]
    # Odd calls (1, 3) were warm matching the golden anchor -> rank #1 must be an odd call!
    rank1 = next(b for b in selected_b if b["rank"] == 1)
    assert rank1["index"] in (1, 3)
    assert rank1["anchor_score"] is not None and rank1["anchor_score"] > 0.7


def test_4_dpo_dataset_export_and_cli_anchor_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    proj = tmp_path / "DpoGame"
    SoundForgeService.init_project(proj)
    svc = SoundForgeService.open(proj)
    prov = _AlternatingTextureProvider(paid=False)

    q = svc.estimate_sfx(
        prompt="iron clang", set_slug="clang", count=3, duration_sec=0.5, provider_instance=prov
    )
    j = svc.generate_sfx(quote_id=q["quote_id"], provider_instance=prov)
    c0, c1, c2 = j.result["candidates"]
    v0 = c0["derived_version_id"] or c0["raw_version_id"]
    v1 = c1["derived_version_id"] or c1["raw_version_id"]
    svc.review_version(v0, approve=True, tags=["great_texture"])
    svc.review_version(v1, approve=False, tags=["too_harsh"])

    # Trained Bradley-Terry model was automatically persisted on review!
    models = svc.list_preference_models()
    assert len(models) >= 1
    assert models[0].embedding_model == ACOUSTIC_MODEL_KEY

    # Export DPO JSONL
    dpo_file = tmp_path / "dpo_pairs.jsonl"
    res_all = svc.export_preference_dataset(out_path=dpo_file, include_implicit=True)
    assert res_all["exported_pairs"] == 2
    lines = dpo_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["chosen_version_id"] == v0
    assert Path(first["chosen_abs_path"]).is_file()

    res_explicit = svc.export_preference_dataset(include_implicit=False)
    assert res_explicit["exported_pairs"] == 1

    # CLI anchor + export-dpo smoke test
    runner = CliRunner()
    r1 = runner.invoke(cli_app, ["prefs", "anchor", v0, "--note", "Golden", "--project", str(proj)])
    assert r1.exit_code == 0, r1.stdout
    r2 = runner.invoke(cli_app, ["prefs", "export-dpo", "--explicit-only", "--project", str(proj)])
    assert r2.exit_code == 0 and v0 in r2.stdout


def test_5_worker_clap_endpoint_web_anchors_and_mcp_step3_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOUNDFORGE_HOME", str(tmp_path / "sf_home"))
    proj = tmp_path / "Step3WebMcp"
    SoundForgeService.init_project(proj)
    svc = SoundForgeService.open(proj)
    src_hit = tmp_path / "hit_01.wav"
    src_hit.write_bytes(_tone_wav_bytes(440.0, duration_sec=0.5))
    s1, _ = svc.ingest_audio(
        src_hit,
        set_slug="hit",
        asset_slug="hit_01",
        prompt="sword clash",
        preset_id="unity_3d_sfx",
    )
    v1 = s1.id

    # 1. Worker CLAP endpoint with mock embedder
    worker_app = create_worker_app(clap_embedder=_MockClapEmbedder())
    wav_file = tmp_path / "probe.wav"
    wav_file.write_bytes(_tone_wav_bytes(300.0, duration_sec=0.4))
    with TestClient(worker_app, base_url="http://127.0.0.1:8100") as w_client:
        h = w_client.get("/health")
        assert h.status_code == 200
        assert "embed_audio" in h.json()["capabilities"]
        emb = request_worker_clap_embedding(
            wav_file,
            worker_url="http://127.0.0.1:8100",
            prompt="metallic sword clash",
            http_client=w_client,
        )
        assert emb is not None
        assert emb.model_key == CLAP_MODEL_KEY
        assert emb.dim == 512
        assert emb.text_alignment == pytest.approx(0.78)

    # 2. Web Studio anchor & DPO API + UI markers
    web_app = create_web_app(proj)
    with TestClient(web_app) as client:
        html = client.get("/").text
        assert "oversampleSelect" in html
        assert "anchorPinBtn" in html

        r_pin = client.post("/api/anchors", json={"version_id": v1, "note": "Golden hit"})
        assert r_pin.status_code == 200
        r_list = client.get("/api/anchors")
        assert r_list.status_code == 200
        assert len(r_list.json()["anchors"]) == 1

        r_del = client.delete(f"/api/anchors/{v1}")
        assert r_del.status_code == 200 and r_del.json()["removed"] is True

        r_dpo = client.get("/api/preferences/export-dpo")
        assert r_dpo.status_code == 200

    # 3. MCP Step 3 tools
    async def _run_mcp() -> None:
        mcp = create_mcp_server(default_project=proj)
        tools = {t.name for t in await mcp.list_tools()}
        assert {"manage_reference_anchors", "export_preference_dataset"}.issubset(tools)

        def _extract(res):
            if res.structured_content is not None:
                return res.structured_content
            return json.loads(res.content[0].text)

        r_pin = await mcp.call_tool(
            "manage_reference_anchors", {"action": "pin", "version_id": v1, "note": "MCP anchor"}
        )
        assert not r_pin.is_error
        assert _extract(r_pin)["version_id"] == v1

        r_dpo = await mcp.call_tool("export_preference_dataset", {})
        assert not r_dpo.is_error
        assert _extract(r_dpo)["format"] == "dpo_jsonl"

    asyncio.run(_run_mcp())
