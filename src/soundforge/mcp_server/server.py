"""MCP 2.x Server (`soundforge-mcp`) exposing all SoundForge tools to coding agents."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

import httpx
from mcp.server.mcpserver import MCPServer

from soundforge.core.env import load_dotenv_file
from soundforge.core.models import ProcessOptions
from soundforge.core.service import SoundForgeService
from soundforge.web.launcher import launch_studio

MCP_INSTRUCTIONS = (
    "SoundForge Agent manages commercial-safe game sound assets (SFX/BGM) using two "
    "open-source AI models: Stable Audio Open Small (SFX/Ambience) and ACE-Step 1.5 (BGM). "
    "Rules: (1) Always call `estimate_sfx`/`estimate_bgm` first and show the user the "
    "compiled prompt, model/license, candidate count, and estimated max cost BEFORE "
    "calling `generate_sfx`/`generate_bgm`. "
    "(2) Prefer non-destructive `process_audio` edits (trim/fade/gain/3-band EQ/highpass/"
    "lowpass/room/loudnorm/true-peak) over regenerating. "
    "(3) Never auto-regenerate on QA warning or rejection without user confirmation. Use "
    "`render_spectrogram` to inspect spectral balance and True Peak metrics. "
    "(4) Call `open_preview` so the user can listen, drag-trim, adjust live EQ, and approve. "
    "(5) Only explicitly approved versions can be exported with `export_asset`."
)


def create_mcp_server(
    default_project: Path | None = None,
    *,
    worker_http_client: httpx.Client | None = None,
) -> MCPServer:
    """Create a configured MCPServer instance backed by SoundForgeService."""
    load_dotenv_file()
    mcp = MCPServer(
        name="soundforge",
        title="CueCraft Studio — Game Sound Asset Agent",
        instructions=MCP_INSTRUCTIONS,
        version="0.1.0",
    )

    def _resolve_root(project_path: str | None) -> Path | None:
        if project_path:
            return Path(project_path).resolve()
        return default_project.resolve() if default_project else None

    def _open_svc(project_path: str | None) -> SoundForgeService:
        return SoundForgeService.open(_resolve_root(project_path))

    @mcp.tool()
    def audio_bible_manage(
        action: Literal["init", "show", "update"] = "show",
        project_path: str | None = None,
        project_name: str | None = None,
        genre: str | None = None,
        tone_keywords: list[str] | None = None,
        materials_and_instruments: list[str] | None = None,
        attack_and_reverb_notes: str | None = None,
        forbidden_elements: list[str] | None = None,
        default_output_dir: str | None = None,
        default_preset: str | None = None,
        commercial_only: bool = True,
    ) -> dict[str, Any]:
        """Initialize, view, or update the project Audio Bible (.sound-agent/audio-bible.yaml)."""
        if action == "init":
            root = _resolve_root(project_path) or Path.cwd().resolve()
            return SoundForgeService.init_project(
                root,
                project_name=project_name,
                genre=genre or "",
                output_dir=default_output_dir or "Assets/Audio",
                default_preset=default_preset or "unity_3d_sfx",
                commercial_only=commercial_only,
            )
        svc = _open_svc(project_path)
        if action == "show":
            return svc.get_audio_bible().model_dump(mode="json")
        updated = svc.update_audio_bible(
            genre=genre,
            tone_keywords=tone_keywords,
            materials_and_instruments=materials_and_instruments,
            attack_and_reverb_notes=attack_and_reverb_notes,
            forbidden_elements=forbidden_elements,
            default_output_dir=default_output_dir,
            default_preset=default_preset,
        )
        return updated.model_dump(mode="json")

    @mcp.tool()
    def estimate_sfx(
        prompt: str,
        project_path: str | None = None,
        set_slug: str | None = None,
        count: int = 3,
        duration_sec: float = 1.5,
        preset_id: str | None = None,
        provider: str | None = None,
        export_subdir: str | None = None,
        oversample_factor: int = 1,
        allow_paid_oversample: bool = False,
    ) -> dict[str, Any]:
        """Dry-run SFX quote returning quote_id, license, compiled prompt, and max cost ceiling."""
        svc = _open_svc(project_path)
        return svc.estimate_sfx(
            prompt=prompt,
            set_slug=set_slug,
            count=count,
            duration_sec=duration_sec,
            preset_id=preset_id,
            provider_override=provider,
            export_subdir=export_subdir,
            oversample_factor=oversample_factor,
            allow_paid_oversample=allow_paid_oversample,
            http_client=worker_http_client,
        )

    @mcp.tool()
    def generate_sfx(
        quote_id: str,
        project_path: str | None = None,
        request_key: str | None = None,
        seed_base: int | None = None,
    ) -> dict[str, Any]:
        """Execute a previously quoted SFX job with atomic budget reservation and QA checks."""
        svc = _open_svc(project_path)
        job = svc.generate_sfx(
            quote_id=quote_id,
            request_key=request_key,
            seed_base=seed_base,
            http_client=worker_http_client,
        )
        return job.model_dump(mode="json")

    @mcp.tool()
    def estimate_bgm(
        prompt: str,
        project_path: str | None = None,
        set_slug: str | None = None,
        count: int = 1,
        duration_sec: float = 36.0,
        bpm: int | None = None,
        instrumental: bool = True,
        loop_crossfade_ms: float | None = None,
        preset_id: str = "bgm_master_wav",
        provider: str | None = None,
        export_subdir: str | None = None,
        quality_mode: Literal["ultra", "high", "fast"] = "ultra",
        oversample_factor: int = 1,
        allow_paid_oversample: bool = False,
    ) -> dict[str, Any]:
        """Dry-run BGM/ambience quote returning quote_id, MIT license, and estimated max cost."""
        svc = _open_svc(project_path)
        return svc.estimate_bgm(
            prompt=prompt,
            set_slug=set_slug,
            count=count,
            duration_sec=duration_sec,
            bpm=bpm,
            instrumental=instrumental,
            loop_crossfade_ms=loop_crossfade_ms,
            preset_id=preset_id,
            provider_override=provider,
            export_subdir=export_subdir,
            quality_mode=quality_mode,
            oversample_factor=oversample_factor,
            allow_paid_oversample=allow_paid_oversample,
            http_client=worker_http_client,
        )

    @mcp.tool()
    def generate_bgm(
        quote_id: str,
        project_path: str | None = None,
        request_key: str | None = None,
        seed_base: int | None = None,
    ) -> dict[str, Any]:
        """Execute a quoted BGM job, preserving raw WAV and creating a LUFS+loop derived asset."""
        svc = _open_svc(project_path)
        job = svc.generate_bgm(
            quote_id=quote_id,
            request_key=request_key,
            seed_base=seed_base,
            http_client=worker_http_client,
        )
        return job.model_dump(mode="json")

    @mcp.tool()
    def configure_worker(
        project_path: str | None = None,
        mode: Literal["local", "remote", "api"] | None = None,
        worker_url: str | None = None,
        sfx_provider: str | None = None,
        bgm_provider: str | None = None,
    ) -> dict[str, Any]:
        """Update project generation worker URL/mode (local 127.0.0.1 <-> LAN <-> Modal GPU)."""
        cfg = _open_svc(project_path).update_worker_config(
            mode=mode,
            worker_url=worker_url,
            sfx_provider=sfx_provider,
            bgm_provider=bgm_provider,
        )
        return cfg.model_dump(mode="json")

    @mcp.tool()
    def get_job(
        job_id: str,
        project_path: str | None = None,
    ) -> dict[str, Any]:
        """Inspect status, candidate versions, and billing state of a generation job or quote."""
        return _open_svc(project_path).get_job(job_id).model_dump(mode="json")

    @mcp.tool()
    def ingest_audio(
        file_path: str,
        set_slug: str,
        asset_slug: str,
        project_path: str | None = None,
        role: str | None = None,
        preset_id: str | None = None,
        default_rel_path: str | None = None,
        prompt: str | None = None,
    ) -> dict[str, Any]:
        """Ingest an existing local audio file verbatim as an immutable raw version + QA."""
        ver, qa = _open_svc(project_path).ingest_audio(
            Path(file_path),
            set_slug=set_slug,
            asset_slug=asset_slug,
            role=role,
            preset_id=preset_id,
            default_rel_path=default_rel_path,
            prompt=prompt,
        )
        return {"version": ver.model_dump(mode="json"), "qa": qa.model_dump(mode="json")}

    @mcp.tool()
    def inspect_audio_qa(
        version_id: str,
        project_path: str | None = None,
        preset_id: str | None = None,
    ) -> dict[str, Any]:
        """Run verified decode + quantitative QA (peak, clipping inheritance, leading silence)."""
        return (
            _open_svc(project_path)
            .inspect_qa(version_id, preset_id=preset_id)
            .model_dump(mode="json")
        )

    @mcp.tool()
    def render_spectrogram(
        version_id: str,
        project_path: str | None = None,
        width: int = 1024,
        height: int = 384,
    ) -> dict[str, Any]:
        """Render a log-scale spectrogram PNG and return True Peak + 6-band spectral QA metrics."""
        return _open_svc(project_path).render_spectrogram(version_id, width=width, height=height)

    @mcp.tool()
    def process_audio(
        version_id: str,
        project_path: str | None = None,
        start_ms: float | None = None,
        end_ms: float | None = None,
        fade_in_ms: float | None = None,
        fade_out_ms: float | None = None,
        gain_db: float | None = None,
        attenuate_peak_to_preset: bool = False,
        loop_crossfade_ms: float | None = None,
        target_lufs: float | None = None,
        use_loudnorm: bool = False,
        true_peak_limit_dbtp: float | None = None,
        highpass_hz: float | None = None,
        lowpass_hz: float | None = None,
        eq_low_db: float | None = None,
        eq_mid_db: float | None = None,
        eq_high_db: float | None = None,
        room_size: float | None = None,
        room_mix: float | None = None,
        preset_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a non-destructive derived child version (unreviewed) with DSP edits + QA."""
        ver, qa = _open_svc(project_path).process_audio(
            version_id,
            ProcessOptions(
                start_ms=start_ms,
                end_ms=end_ms,
                fade_in_ms=fade_in_ms,
                fade_out_ms=fade_out_ms,
                gain_db=gain_db,
                attenuate_peak_to_preset=attenuate_peak_to_preset,
                loop_crossfade_ms=loop_crossfade_ms,
                target_lufs=target_lufs,
                use_loudnorm=use_loudnorm,
                true_peak_limit_dbtp=true_peak_limit_dbtp,
                highpass_hz=highpass_hz,
                lowpass_hz=lowpass_hz,
                eq_low_db=eq_low_db,
                eq_mid_db=eq_mid_db,
                eq_high_db=eq_high_db,
                room_size=room_size,
                room_mix=room_mix,
                preset_id=preset_id,
            ),
        )
        return {"version": ver.model_dump(mode="json"), "qa": qa.model_dump(mode="json")}

    @mcp.tool()
    def list_versions(
        project_path: str | None = None,
        set_slug: str | None = None,
        asset_slug: str | None = None,
    ) -> dict[str, Any]:
        """List sets, assets, parent-child version trees (including Web GUI edits), and exports."""
        return _open_svc(project_path).list_versions(set_slug=set_slug, asset_slug=asset_slug)

    @mcp.tool()
    def review_version(
        version_id: str,
        approve: bool,
        project_path: str | None = None,
        note: str = "",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Approve or reject a version with optional 1-click texture/quality feedback tags."""
        ver, qa, learning = _open_svc(project_path).review_version_with_learning(
            version_id, approve=approve, note=note, tags=tags
        )
        return {
            "version": ver.model_dump(mode="json"),
            "qa": qa.model_dump(mode="json") if qa else None,
            "learning": learning,
        }

    @mcp.tool()
    def preference_profile_manage(
        action: Literal[
            "show",
            "tags",
            "toggle_rule",
            "pin_rule",
            "set_enabled",
            "reset",
            "promote_to_bible",
            "configure_hub",
            "sync_hub",
        ] = "show",
        project_path: str | None = None,
        rule_id: str | None = None,
        enabled: bool | None = None,
        pinned: bool | None = None,
        clear_history: bool = False,
        hub_url: str | None = None,
        share_anonymous_signals: bool | None = None,
        share_generated_audio_for_training: bool | None = None,
    ) -> dict[str, Any]:
        """Inspect, toggle, pin, reset, promote, or Hub-sync learned sound preference rules."""
        if action == "tags":
            return {"feedback_tags": SoundForgeService.get_feedback_tags()}
        svc = _open_svc(project_path)
        if action == "show":
            return {
                "preferences": svc.get_preferences().model_dump(mode="json"),
                "hub": svc.get_config().hub.model_dump(mode="json"),
                "pending_sync_count": svc.store.count_pending_sync_events(),
            }
        if action == "toggle_rule":
            if not rule_id or enabled is None:
                raise ValueError("rule_id and enabled are required for action='toggle_rule'.")
            return svc.toggle_preference_rule(rule_id, enabled=enabled).model_dump(mode="json")
        if action == "pin_rule":
            if not rule_id or pinned is None:
                raise ValueError("rule_id and pinned are required for action='pin_rule'.")
            return svc.pin_preference_rule(rule_id, pinned=pinned).model_dump(mode="json")
        if action == "set_enabled":
            if enabled is None:
                raise ValueError("enabled is required for action='set_enabled'.")
            return svc.set_preferences_enabled(enabled).model_dump(mode="json")
        if action == "reset":
            return svc.reset_preferences(clear_history=clear_history).model_dump(mode="json")
        if action == "promote_to_bible":
            if not rule_id:
                raise ValueError("rule_id is required for action='promote_to_bible'.")
            return svc.promote_preference_rule_to_bible(rule_id)
        if action == "configure_hub":
            cfg = svc.update_hub_config(
                enabled=enabled,
                hub_url=hub_url,
                share_anonymous_signals=share_anonymous_signals,
                share_generated_audio_for_training=share_generated_audio_for_training,
            )
            return cfg.hub.model_dump(mode="json")
        return svc.sync_hub(http_client=worker_http_client)

    @mcp.tool()
    def analyze_game_profile(
        project_path: str | None = None,
        user_description: str = "",
        apply_to_bible: bool = False,
    ) -> dict[str, Any]:
        """Auto-scan game folder, docs, and audio to infer genre/setting/art style & Audio Bible."""
        prof = _open_svc(project_path).analyze_game_profile(
            user_description=user_description,
            apply_to_bible=apply_to_bible,
        )
        return prof.model_dump(mode="json")

    @mcp.tool()
    def recommend_sound_plan(
        scene_or_prompt: str,
        modality: Literal["sfx", "bgm", "ambience"] = "bgm",
        project_path: str | None = None,
        allow_cc_by: bool = True,
    ) -> dict[str, Any]:
        """Recommend instruments, CC0/CC BY sample packs, engine, and mixing profile for a scene."""
        rec = _open_svc(project_path).recommend_sound_plan(
            scene_or_prompt=scene_or_prompt,
            modality=modality,
            allow_cc_by=allow_cc_by,
        )
        return rec.model_dump(mode="json")

    @mcp.tool()
    def manage_reference_anchors(
        action: Literal["list", "pin", "unpin"] = "list",
        version_id: str | None = None,
        note: str = "",
        modality: Literal["sfx", "bgm", "ambience"] | None = None,
        project_path: str | None = None,
    ) -> dict[str, Any]:
        """List, pin, or unpin golden reference audio anchors for texture similarity ranking."""
        svc = _open_svc(project_path)
        if action == "pin":
            if not version_id:
                raise ValueError("version_id is required when action='pin'.")
            anc = svc.add_reference_anchor(version_id, note=note)
            return anc.model_dump(mode="json")
        if action == "unpin":
            if not version_id:
                raise ValueError("version_id is required when action='unpin'.")
            return {"version_id": version_id, "removed": svc.remove_reference_anchor(version_id)}
        anchors = svc.list_reference_anchors(modality=modality)
        models = svc.list_preference_models()
        return {
            "anchors": [a.model_dump(mode="json") for a in anchors],
            "preference_models": [m.model_dump(mode="json") for m in models],
        }

    @mcp.tool()
    def export_preference_dataset(
        project_path: str | None = None,
        out_path: str | None = None,
        modality: Literal["sfx", "bgm", "ambience"] | None = None,
        include_implicit: bool = True,
    ) -> dict[str, Any]:
        """Export active preference pairs as Step 4 DPO/LoRA training JSONL."""
        return _open_svc(project_path).export_preference_dataset(
            out_path=Path(out_path) if out_path else None,
            modality=modality,
            include_implicit=include_implicit,
        )

    @mcp.tool()
    def export_asset(
        version_id: str,
        project_path: str | None = None,
        target_rel_path: str | None = None,
        preset_id: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Atomically export an approved version to the game output folder, preserving .meta."""
        rec = _open_svc(project_path).export_asset(
            version_id,
            target_rel_path=target_rel_path,
            preset_id=preset_id,
            force=force,
        )
        return rec.model_dump(mode="json")

    @mcp.tool()
    def export_compliance_report(
        project_path: str | None = None,
        fmt: Literal["md", "json"] = "md",
    ) -> str:
        """Generate a commercial licensing and provenance report for all exported assets."""
        return _open_svc(project_path).export_compliance_report(fmt=fmt)

    @mcp.tool()
    def open_preview(
        project_path: str | None = None,
        port: int = 8200,
        with_worker: bool = True,
        worker_port: int = 8100,
        open_browser: bool = False,
    ) -> dict[str, object]:
        """Start Local Web Studio on 127.0.0.1 and return its URL for listening/trimming/A-B."""
        root = _resolve_root(project_path) or Path.cwd().resolve()
        return launch_studio(
            root,
            port=port,
            with_worker=with_worker,
            worker_port=worker_port,
            open_browser=open_browser,
            blocking=False,
        )

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SoundForge MCP Server over stdio.")
    parser.add_argument(
        "--project",
        type=Path,
        default=None,
        help="Default game project root path.",
    )
    args = parser.parse_args()
    server = create_mcp_server(default_project=args.project)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
