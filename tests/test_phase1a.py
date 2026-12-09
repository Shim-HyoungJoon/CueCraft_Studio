"""Phase 1A acceptance tests: storage, QA, DSP, Unity .meta export, and compliance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from soundforge.cli import app
from soundforge.core.exporter import (
    ExportBlockedError,
    ExportConflictError,
    ExportNotApprovedError,
    ExportPathError,
)
from soundforge.core.models import ProcessOptions
from soundforge.core.qa import sha256_file
from soundforge.core.service import SoundForgeService
from soundforge.providers.base import (
    CommercialPolicyError,
    CommercialPolicyGuard,
    ProviderCapabilities,
)


def test_1_init_and_gitignore_hygiene(tmp_path: Path) -> None:
    project_root = tmp_path / "MyDarkRPG"
    project_root.mkdir()

    res = SoundForgeService.init_project(
        project_root,
        project_name="MyDarkRPG",
        genre="Dark Fantasy Action RPG",
        output_dir="Assets/Audio",
        default_preset="unity_3d_sfx",
    )
    assert res["gitignore_updated"] is True

    agent_dir = project_root / ".sound-agent"
    assert (agent_dir / "audio-bible.yaml").is_file()
    assert (agent_dir / "config.yaml").is_file()
    assert (agent_dir / "state.sqlite").is_file()
    assert (agent_dir / "manifest.json").is_file()
    assert (agent_dir / "workspace").is_dir()

    gitignore = (project_root / ".gitignore").read_text(encoding="utf-8")
    assert ".sound-agent/state.sqlite" in gitignore
    assert ".sound-agent/manifest.json" in gitignore
    assert ".sound-agent/workspace/" in gitignore
    # Audio Bible must stay Git-trackable for team sharing
    assert "audio-bible.yaml" not in gitignore

    # Re-initializing is idempotent and does not duplicate .gitignore entries
    res2 = SoundForgeService.init_project(project_root)
    assert res2["gitignore_updated"] is False
    assert gitignore == (project_root / ".gitignore").read_text(encoding="utf-8")


def test_2_immutable_raw_and_set_asset_version_separation(
    tmp_path: Path, sample_wavs: dict[str, Path]
) -> None:
    project_root = tmp_path / "GameProj"
    SoundForgeService.init_project(project_root)
    svc = SoundForgeService.open(project_root)

    v1_01, qa_01 = svc.ingest_audio(
        sample_wavs["hit_01"],
        set_slug="sword_hit",
        asset_slug="sword_hit_01",
        default_rel_path="SFX/Combat/sword_hit_01.wav",
    )
    v1_02, qa_02 = svc.ingest_audio(
        sample_wavs["hit_02"],
        set_slug="sword_hit",
        asset_slug="sword_hit_02",
        default_rel_path="SFX/Combat/sword_hit_02.wav",
    )
    v1_03, qa_03 = svc.ingest_audio(
        sample_wavs["hit_03"],
        set_slug="sword_hit",
        asset_slug="sword_hit_03",
        default_rel_path="SFX/Combat/sword_hit_03.wav",
    )

    assert qa_01.verdict == "pass"
    assert qa_02.verdict == "pass"
    assert qa_03.verdict == "pass"

    raw_02_path = svc.paths.agent_dir / v1_02.rel_path
    raw_02_sha_before = sha256_file(raw_02_path)

    # Trim only sword_hit_02 tail to 300ms with 30ms fade-out
    v2_02, qa_v2_02 = svc.process_audio(
        v1_02.id,
        ProcessOptions(end_ms=300.0, fade_out_ms=30.0, preset_id="unity_3d_sfx"),
    )

    assert v2_02.id == "sword_hit_02@v2"
    assert v2_02.parent_version_id == v1_02.id
    assert v2_02.kind == "derived"
    assert 280 <= v2_02.duration_ms <= 320
    assert qa_v2_02.verdict == "pass"

    # Original raw file bytes must remain strictly immutable
    assert sha256_file(raw_02_path) == raw_02_sha_before

    # Assets 01 and 03 remain untouched with only 1 version each
    tree = svc.list_versions(set_slug="sword_hit")
    assert len(tree["sets"]) == 1
    assets_by_slug = {a["slug"]: a for a in tree["sets"][0]["assets"]}
    assert set(assets_by_slug) == {"sword_hit_01", "sword_hit_02", "sword_hit_03"}
    assert len(assets_by_slug["sword_hit_01"]["versions"]) == 1
    assert len(assets_by_slug["sword_hit_02"]["versions"]) == 2
    assert len(assets_by_slug["sword_hit_03"]["versions"]) == 1


def test_3_precision_qa_leading_silence_clipping_inheritance_quiet_and_silent(
    tmp_path: Path, sample_wavs: dict[str, Path]
) -> None:
    project_root = tmp_path / "QAProj"
    SoundForgeService.init_project(project_root)
    svc = SoundForgeService.open(project_root)

    # 3a. 85ms leading silence: flagged as candidate, NEVER auto-trimmed
    ver_lead, qa_lead = svc.ingest_audio(
        sample_wavs["leading_silence_85ms"],
        set_slug="qa_tests",
        asset_slug="whoosh_hit",
    )
    assert qa_lead.verdict == "needs_review"
    assert qa_lead.leading_silence_ms is not None and 75.0 <= qa_lead.leading_silence_ms <= 95.0
    assert qa_lead.leading_silence_candidate_ms == qa_lead.leading_silence_ms
    assert ver_lead.duration_ms >= 590  # Raw untouched

    # Explicit user trim removes leading silence and passes QA
    ver_lead_trimmed, qa_lead_trimmed = svc.process_audio(
        ver_lead.id,
        ProcessOptions(start_ms=84.0, preset_id="unity_3d_sfx"),
    )
    assert qa_lead_trimmed.verdict == "pass"
    assert qa_lead_trimmed.leading_silence_candidate_ms is None
    assert ver_lead_trimmed.duration_ms < ver_lead.duration_ms

    # 3b. Clipped audio: peak attenuation lowers peak to <= -1 dBFS,
    #     AND inherited_clipping_warning stays True!
    ver_clip, qa_clip = svc.ingest_audio(
        sample_wavs["clipped"],
        set_slug="qa_tests",
        asset_slug="clipped_hit",
    )
    assert qa_clip.clipping_suspected is True
    assert qa_clip.verdict == "needs_review"

    ver_clip_att, qa_clip_att = svc.process_audio(
        ver_clip.id,
        ProcessOptions(attenuate_peak_to_preset=True, preset_id="unity_3d_sfx"),
    )
    assert qa_clip_att.peak_dbfs is not None and qa_clip_att.peak_dbfs <= -0.95
    assert qa_clip_att.clipping_suspected is False
    assert qa_clip_att.inherited_clipping_warning is True
    assert qa_clip_att.verdict == "needs_review"
    assert ver_clip_att.edit_params["attenuation_applied_db"] < 0.0

    # 3c. Quiet sound (-18 dBFS): attenuate_peak MUST NOT boost quiet signals
    ver_quiet, qa_quiet = svc.ingest_audio(
        sample_wavs["quiet_minus18"],
        set_slug="qa_tests",
        asset_slug="quiet_cloth",
    )
    assert qa_quiet.peak_dbfs is not None and -19.0 <= qa_quiet.peak_dbfs <= -17.0

    ver_quiet_proc, qa_quiet_proc = svc.process_audio(
        ver_quiet.id,
        ProcessOptions(attenuate_peak_to_preset=True, preset_id="unity_3d_sfx"),
    )
    assert ver_quiet_proc.edit_params["attenuation_applied_db"] == 0.0
    assert qa_quiet_proc.peak_dbfs is not None and -19.0 <= qa_quiet_proc.peak_dbfs <= -17.0

    # 3d. All-silent audio: verdict='blocked', export unconditionally blocked even if reviewed
    ver_silent, qa_silent = svc.ingest_audio(
        sample_wavs["all_silent"],
        set_slug="qa_tests",
        asset_slug="empty_hit",
    )
    assert qa_silent.is_all_silent is True
    assert qa_silent.verdict == "blocked"
    svc.review_version(ver_silent.id, approve=True, note="testing block override prevention")
    with pytest.raises(ExportBlockedError):
        svc.export_asset(ver_silent.id)

    # 3e. Stereo 44.1kHz hot WAV -> converted to Mono 48kHz 16-bit WAV + peak attenuated
    ver_st, qa_st = svc.ingest_audio(
        sample_wavs["stereo_44k_hot"],
        set_slug="qa_tests",
        asset_slug="stereo_raw",
        preset_id="unity_3d_sfx",
    )
    assert qa_st.verdict == "needs_review"
    ver_st_fixed, qa_st_fixed = svc.process_audio(
        ver_st.id,
        ProcessOptions(attenuate_peak_to_preset=True, preset_id="unity_3d_sfx"),
    )
    assert ver_st_fixed.channels == 1
    assert ver_st_fixed.sample_rate == 48000
    assert ver_st_fixed.bit_depth == 16
    assert ver_st_fixed.codec == "pcm_s16le"
    assert qa_st_fixed.verdict == "pass"


def test_4_approval_non_inheritance_and_unity_meta_safe_reexport(
    tmp_path: Path, sample_wavs: dict[str, Path]
) -> None:
    project_root = tmp_path / "UnityGame"
    SoundForgeService.init_project(
        project_root, output_dir="Assets/Audio", default_preset="unity_3d_sfx"
    )
    svc = SoundForgeService.open(project_root)

    v1_01, _ = svc.ingest_audio(
        sample_wavs["hit_01"],
        set_slug="sword_hit",
        asset_slug="sword_hit_01",
        default_rel_path="SFX/Combat/sword_hit_01.wav",
    )
    v1_02, _ = svc.ingest_audio(
        sample_wavs["hit_02"],
        set_slug="sword_hit",
        asset_slug="sword_hit_02",
        default_rel_path="SFX/Combat/sword_hit_02.wav",
    )
    v1_03, _ = svc.ingest_audio(
        sample_wavs["hit_03"],
        set_slug="sword_hit",
        asset_slug="sword_hit_03",
        default_rel_path="SFX/Combat/sword_hit_03.wav",
    )

    # Unapproved export must fail
    with pytest.raises(ExportNotApprovedError):
        svc.export_asset(v1_02.id)

    # Approve and export initial 3-asset combat set
    for v in (v1_01, v1_02, v1_03):
        svc.review_version(v.id, approve=True)
        svc.export_asset(v.id)

    combat_dir = project_root / "Assets" / "Audio" / "SFX" / "Combat"
    f01 = combat_dir / "sword_hit_01.wav"
    f02 = combat_dir / "sword_hit_02.wav"
    f03 = combat_dir / "sword_hit_03.wav"
    sha_01_before = sha256_file(f01)
    sha_02_before = sha256_file(f02)
    sha_03_before = sha256_file(f03)

    # Simulate Unity generating sword_hit_02.wav.meta with GUID & 3D import settings
    meta_02 = combat_dir / "sword_hit_02.wav.meta"
    meta_content = (
        "fileFormatVersion: 2\n"
        "guid: 8a9f0123456789abcdef0123456789ab\n"
        "AudioImporter:\n"
        "  forceToMono: 1\n"
    )
    meta_02.write_text(meta_content, encoding="utf-8")
    meta_sha_before = sha256_file(meta_02)

    # Trim ONLY sword_hit_02 tail -> v2 must start as 'unreviewed' (NO parent approval inheritance!)
    v2_02, _ = svc.process_audio(
        v1_02.id,
        ProcessOptions(end_ms=350.0, fade_out_ms=25.0, preset_id="unity_3d_sfx"),
    )
    assert v2_02.review_status == "unreviewed"

    # Existing exported file must NOT change before explicit approval + re-export
    assert sha256_file(f02) == sha_02_before
    with pytest.raises(ExportNotApprovedError):
        svc.export_asset(v2_02.id)

    # Explicitly approve v2_02 and re-export to same Unity path
    svc.review_version(v2_02.id, approve=True, note="Tighter reverb tail")
    exp2 = svc.export_asset(v2_02.id)

    assert exp2.meta_preserved is True
    assert sha256_file(meta_02) == meta_sha_before
    assert meta_02.read_text(encoding="utf-8") == meta_content
    # 01 and 03 untouched, 02 updated to v2
    assert sha256_file(f01) == sha_01_before
    assert sha256_file(f03) == sha_03_before
    assert sha256_file(f02) == v2_02.sha256
    assert sha256_file(f02) != sha_02_before


def test_5_export_path_traversal_and_external_modification_guards(
    tmp_path: Path, sample_wavs: dict[str, Path]
) -> None:
    project_root = tmp_path / "SecProj"
    SoundForgeService.init_project(project_root, output_dir="Assets/Audio")
    svc = SoundForgeService.open(project_root)

    v1, _ = svc.ingest_audio(sample_wavs["hit_01"], set_slug="sec", asset_slug="sec_01")
    svc.review_version(v1.id, approve=True)

    # Path traversal outside Assets/Audio must be blocked
    with pytest.raises(ExportPathError):
        svc.export_asset(v1.id, target_rel_path="../../escaped.wav")

    # Untracked pre-existing file at destination must block without --force
    untracked = project_root / "Assets" / "Audio" / "SFX" / "manual.wav"
    untracked.parent.mkdir(parents=True, exist_ok=True)
    untracked.write_bytes(b"preexisting-manual-audio")
    with pytest.raises(ExportConflictError):
        svc.export_asset(v1.id, target_rel_path="SFX/manual.wav", force=False)

    # Explicit force succeeds
    svc.export_asset(v1.id, target_rel_path="SFX/manual.wav", force=True)
    assert sha256_file(untracked) == v1.sha256

    # External tampering after tracked export must block without --force
    untracked.write_bytes(b"externally-edited-in-audacity")
    with pytest.raises(ExportConflictError):
        svc.export_asset(v1.id, target_rel_path="SFX/manual.wav", force=False)

    # Explicit force replaces after user confirmation
    svc.export_asset(v1.id, target_rel_path="SFX/manual.wav", force=True)
    assert sha256_file(untracked) == v1.sha256


def test_6_commercial_policy_guard_and_compliance_report(
    tmp_path: Path, sample_wavs: dict[str, Path]
) -> None:
    guard = CommercialPolicyGuard(commercial_only=True)

    # Commercial-safe Combination B models pass
    guard.assert_allowed(
        ProviderCapabilities(
            provider_id="local_worker",
            model_id="stabilityai/stable-audio-open-small",
            modalities=("sfx", "ambience"),
            max_duration_sec=11.0,
            supports_batch=True,
            supports_reference=False,
            default_output_codec="wav",
            license_id="stability-community-1m",
            commercial_cleared=True,
            terms_url="https://stability.ai/license",
            revenue_cap_usd=1_000_000,
            requires_hf_token=True,
        )
    )
    guard.assert_allowed(
        ProviderCapabilities(
            provider_id="local_worker",
            model_id="ace-step/ACE-Step-1.5",
            modalities=("bgm",),
            max_duration_sec=600.0,
            supports_batch=True,
            supports_reference=True,
            default_output_codec="wav",
            license_id="MIT",
            commercial_cleared=True,
            terms_url="https://github.com/ace-step/ACE-Step-1.5/blob/main/LICENSE",
        )
    )

    # Non-commercial models must be blocked even if someone marks commercial_cleared=True
    for bad_model in (
        "declare-lab/TangoFlux",
        "hkchengrex/MMAudio",
        "facebook/musicgen-medium",
        "yue2",
    ):
        with pytest.raises(CommercialPolicyError):
            guard.assert_allowed(
                ProviderCapabilities(
                    provider_id="local_worker",
                    model_id=bad_model,
                    modalities=("sfx",),
                    max_duration_sec=10.0,
                    supports_batch=False,
                    supports_reference=False,
                    default_output_codec="wav",
                    license_id="CC-BY-NC-4.0",
                    commercial_cleared=True,
                    terms_url="https://example.com",
                )
            )

    # Project ingest blocks non-commercial assets under commercial_only=True
    project_root = tmp_path / "CommercialProj"
    SoundForgeService.init_project(project_root, commercial_only=True)
    svc = SoundForgeService.open(project_root)

    with pytest.raises(CommercialPolicyError):
        svc.ingest_audio(
            sample_wavs["hit_01"],
            set_slug="bad",
            asset_slug="bad_01",
            provider_id="local_worker",
            model_id="declare-lab/TangoFlux",
            license_id="non-commercial",
            commercial_cleared=False,
        )

    # Approved commercial asset appears accurately in MD & JSON compliance reports
    v1, _ = svc.ingest_audio(
        sample_wavs["hit_01"],
        set_slug="combat",
        asset_slug="sword_01",
        provider_id="local_worker",
        model_id="stabilityai/stable-audio-open-small",
        license_id="stability-community-1m",
        commercial_cleared=True,
        terms_url="https://stability.ai/license",
        prompt="sharp iron sword metallic slash, short tail",
    )
    svc.review_version(v1.id, approve=True)
    svc.export_asset(v1.id, target_rel_path="SFX/Combat/sword_01.wav")

    md_report = svc.export_compliance_report(fmt="md")
    assert "stabilityai/stable-audio-open-small" in md_report
    assert "stability-community-1m" in md_report
    assert "SFX/Combat/sword_01.wav" in md_report

    json_report = json.loads(svc.export_compliance_report(fmt="json"))
    assert json_report["summary"]["total_exported_assets"] == 1
    assert json_report["summary"]["all_commercial_cleared"] is True
    assert json_report["assets"][0]["version_id"] == v1.id


def test_7_cli_end_to_end_workflow_and_manifest_snapshot(
    tmp_path: Path, sample_wavs: dict[str, Path]
) -> None:
    runner = CliRunner()
    project_root = tmp_path / "CliGame"
    project_root.mkdir()

    r_init = runner.invoke(
        app,
        ["init", str(project_root), "--genre", "Dark Fantasy", "--preset", "generic_sfx_mono"],
    )
    assert r_init.exit_code == 0, r_init.output

    r_bible = runner.invoke(
        app,
        [
            "bible",
            "update",
            "--project",
            str(project_root),
            "--tone",
            "metallic, dry, sharp",
            "--materials",
            "iron sword, stone floor",
        ],
    )
    assert r_bible.exit_code == 0, r_bible.output

    r_ing = runner.invoke(
        app,
        [
            "ingest",
            str(sample_wavs["hit_02"]),
            "--set",
            "combat",
            "--asset",
            "blade_01",
            "--project",
            str(project_root),
        ],
    )
    assert r_ing.exit_code == 0, r_ing.output

    r_proc = runner.invoke(
        app,
        [
            "process",
            "blade_01@v1",
            "--end-ms",
            "320",
            "--fade-out-ms",
            "20",
            "--attenuate-peak",
            "--preset",
            "generic_sfx_mono",
            "--project",
            str(project_root),
        ],
    )
    assert r_proc.exit_code == 0, r_proc.output

    r_rev = runner.invoke(
        app,
        [
            "review",
            "blade_01@v2",
            "--approve",
            "--note",
            "Crisp hit",
            "--project",
            str(project_root),
        ],
    )
    assert r_rev.exit_code == 0, r_rev.output

    r_exp = runner.invoke(
        app,
        [
            "export",
            "blade_01@v2",
            "--to",
            "SFX/blade_01.wav",
            "--project",
            str(project_root),
        ],
    )
    assert r_exp.exit_code == 0, r_exp.output
    assert (project_root / "Assets" / "Audio" / "SFX" / "blade_01.wav").is_file()

    r_adp = runner.invoke(
        app,
        [
            "adoption-log",
            "--version",
            "blade_01@v2",
            "--adopted",
            "--retained-7d",
            "--work-seconds",
            "95",
            "--notes",
            "Kept in combat scene",
            "--project",
            str(project_root),
        ],
    )
    assert r_adp.exit_code == 0, r_adp.output

    r_ver = runner.invoke(app, ["versions", "--json", "--project", str(project_root)])
    assert r_ver.exit_code == 0, r_ver.output
    payload = json.loads(r_ver.output)
    assert payload["read_only_snapshot"] is True
    assert len(payload["sets"][0]["assets"][0]["versions"]) == 2

    # Read-only manifest snapshot on disk matches SQLite state
    manifest = json.loads(
        (project_root / ".sound-agent" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["sets"][0]["assets"][0]["versions"][1]["review_status"] == "approved"
