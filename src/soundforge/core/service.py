"""Unified Command Handler — single source of truth called by CLI, MCP, and Web UI."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from soundforge.core.compliance import render_compliance_report
from soundforge.core.dsp import ingest_raw_bytes, process_audio_file, warm_playback_caches
from soundforge.core.embeddings import extract_acoustic_32d_from_file, vector_to_blob
from soundforge.core.exporter import export_approved_version
from soundforge.core.gdd import (
    delete_game_doc as remove_saved_game_doc,
)
from soundforge.core.gdd import (
    list_game_docs as read_saved_game_docs,
)
from soundforge.core.gdd import (
    load_game_docs_text,
)
from soundforge.core.gdd import (
    save_game_doc as persist_game_doc,
)
from soundforge.core.generation import (
    estimate_bgm_job,
    estimate_sfx_job,
    execute_bgm_job,
    execute_sfx_job,
    utc_day_start_iso,
)
from soundforge.core.models import (
    AdoptionLogRecord,
    ArtStyle,
    AudioBible,
    BudgetSummary,
    ExportRecord,
    GameProfile,
    JobRecord,
    PreferenceModelRecord,
    PreferenceProfile,
    ProcessOptions,
    ProjectConfig,
    QAReport,
    ReferenceAnchorRecord,
    SoundPlanRecommendation,
    TargetPlatform,
    VersionRecord,
    utc_now_iso,
)
from soundforge.core.preferences import (
    classify_sound_category,
    list_feedback_tags,
    modality_from_role,
    promote_rule_to_bible_updates,
    rebuild_preference_profile,
    record_review_learning_signals,
    validate_feedback_tags,
)
from soundforge.core.presets import AudioPreset, get_preset
from soundforge.core.profiler import analyze_game_project
from soundforge.core.project import (
    ProjectPaths,
    find_project_root,
    init_project_files,
    load_audio_bible,
    load_game_profile,
    load_preferences,
    load_project_config,
    save_audio_bible,
    save_game_profile,
    save_preferences,
    save_project_config,
)
from soundforge.core.qa import inspect_audio_file, render_spectrogram_png, sha256_file
from soundforge.core.ranker import (
    export_dpo_preference_dataset,
    train_and_store_preference_models,
)
from soundforge.core.recommender import (
    recommend_sound_plan as build_sound_plan_recommendation,
)
from soundforge.core.recommender import (
    route_prompt_automatically,
)
from soundforge.core.storage import StateStore
from soundforge.core.sync import (
    export_telemetry_bundle as build_telemetry_bundle,
)
from soundforge.core.sync import (
    import_priors_snapshot_file,
    load_cached_global_priors,
    sync_with_hub,
)
from soundforge.providers.base import CommercialPolicyGuard, ProviderCapabilities


class SoundForgeService:
    """Project-scoped facade orchestrating storage, DSP, QA, export, and compliance."""

    def __init__(self, paths: ProjectPaths) -> None:
        self.paths = paths
        self.store = StateStore(paths.db)

    @classmethod
    def open(cls, project_root: Path | None = None) -> SoundForgeService:
        """Open an initialized SoundForge project (auto-discovers `.sound-agent/` if omitted)."""
        root = project_root.resolve() if project_root is not None else find_project_root()
        paths = ProjectPaths.from_root(root)
        if not paths.agent_dir.is_dir():
            find_project_root(root)  # Raises ProjectNotInitializedError with clear message
        service = cls(paths)
        service.store.initialize()
        return service

    @classmethod
    def init_project(
        cls,
        project_root: Path,
        *,
        project_name: str | None = None,
        genre: str = "",
        output_dir: str = "Assets/Audio",
        default_preset: str = "unity_3d_sfx",
        commercial_only: bool = True,
    ) -> dict[str, Any]:
        """Initialize `.sound-agent/`, SQLite ledger, YAML configs, and `.gitignore`."""
        paths, bible, config, gitignore_updated = init_project_files(
            project_root,
            project_name=project_name,
            genre=genre,
            output_dir=output_dir,
            default_preset=default_preset,
            commercial_only=commercial_only,
        )
        store = StateStore(paths.db)
        store.initialize()
        store.write_manifest_snapshot(paths.manifest)
        return {
            "project_root": str(paths.root),
            "agent_dir": str(paths.agent_dir),
            "audio_bible": bible.model_dump(mode="json"),
            "config": config.model_dump(mode="json"),
            "gitignore_updated": gitignore_updated,
        }

    def get_audio_bible(self) -> AudioBible:
        return load_audio_bible(self.paths)

    def get_config(self) -> ProjectConfig:
        return load_project_config(self.paths)

    def get_preferences(self) -> PreferenceProfile:
        return load_preferences(self.paths)

    def get_game_profile(self) -> GameProfile | None:
        return load_game_profile(self.paths)

    def list_game_docs(self) -> list[dict[str, Any]]:
        """List uploaded game design documents stored for atmosphere/profile analysis."""
        return read_saved_game_docs(self.paths.agent_dir)

    def upload_game_doc(self, filename: str, data: bytes) -> dict[str, Any]:
        """Extract text from an uploaded GDD (PDF/DOCX/PPTX/MD/TXT) and store it in the project."""
        return persist_game_doc(self.paths.agent_dir, filename, data)

    def delete_game_doc(self, doc_id: str) -> bool:
        """Delete an uploaded GDD document by doc_id."""
        return remove_saved_game_doc(self.paths.agent_dir, doc_id)

    def analyze_game_profile(
        self,
        *,
        user_description: str = "",
        apply_to_bible: bool = False,
        llm_http_client: Any | None = None,
    ) -> GameProfile:
        """Scan project directory, uploaded GDD docs, and audio to infer and save GameProfile."""
        bible = self.get_audio_bible()
        recent_jobs = self.store.list_jobs(limit=20)
        recent_prompts = [
            str(j.payload["prompt"])
            for j in recent_jobs
            if isinstance(j.payload, dict) and j.payload.get("prompt")
        ]
        extra_docs = load_game_docs_text(self.paths.agent_dir)
        profile = analyze_game_project(
            self.paths.root,
            bible=bible,
            user_description=user_description,
            recent_prompts=recent_prompts,
            extra_docs=extra_docs,
            llm_http_client=llm_http_client,
        )
        if apply_to_bible and profile.suggested_audio_bible:
            sugg = profile.suggested_audio_bible
            self.update_audio_bible(
                genre=sugg.get("genre"),
                tone_keywords=sugg.get("tone_keywords"),
                materials_and_instruments=sugg.get("materials_and_instruments"),
                attack_and_reverb_notes=sugg.get("attack_and_reverb_notes"),
                default_preset=sugg.get("default_preset"),
            )
            profile = profile.model_copy(
                update={"confirmed_by_user": True, "updated_at": utc_now_iso()}
            )
        save_game_profile(self.paths, profile)
        return profile

    def update_game_profile(
        self,
        *,
        primary_genre: str | None = None,
        sub_genres: list[str] | None = None,
        setting_era: str | None = None,
        art_style: ArtStyle | None = None,
        target_platform: TargetPlatform | None = None,
        confirmed_by_user: bool | None = None,
    ) -> GameProfile:
        """Manually refine the saved GameProfile and update its style_bucket_key."""
        current = self.get_game_profile() or self.analyze_game_profile()
        updates: dict[str, Any] = {}
        if primary_genre is not None:
            updates["primary_genre"] = primary_genre.strip().lower()
        if sub_genres is not None:
            updates["sub_genres"] = [s.strip().lower() for s in sub_genres if s.strip()]
        if setting_era is not None:
            updates["setting_era"] = setting_era.strip().lower()
        if art_style is not None:
            updates["art_style"] = art_style
        if target_platform is not None:
            updates["target_platform"] = target_platform
        if confirmed_by_user is not None:
            updates["confirmed_by_user"] = confirmed_by_user
        if updates:
            eff_genre = updates.get("primary_genre", current.primary_genre)
            eff_setting = updates.get("setting_era", current.setting_era)
            eff_art = updates.get("art_style", current.art_style)
            updates["style_bucket_key"] = f"{eff_genre}:{eff_setting}:{eff_art}"
            updates["updated_at"] = utc_now_iso()
            current = current.model_copy(update=updates)
            save_game_profile(self.paths, current)
        return current

    def recommend_sound_plan(
        self,
        *,
        scene_or_prompt: str,
        modality: Literal["sfx", "bgm", "ambience"] = "bgm",
        allow_cc_by: bool = True,
        instruments_dir: Path | None = None,
        home_dir: Path | None = None,
        worker_connected: bool | None = None,
    ) -> SoundPlanRecommendation:
        """Recommend tailored instruments, sample packs, engine, and mixing profile."""
        profile = self.get_game_profile()
        if profile is None:
            profile = self.analyze_game_profile(user_description=scene_or_prompt)
        return build_sound_plan_recommendation(
            scene_or_prompt=scene_or_prompt,
            modality=modality,
            game_profile=profile,
            bible=self.get_audio_bible(),
            preferences=self.get_preferences(),
            instruments_dir=instruments_dir,
            allow_cc_by=allow_cc_by,
            home_dir=home_dir,
            worker_connected=worker_connected,
        )

    @staticmethod
    def get_feedback_tags() -> list[dict[str, Any]]:
        return list_feedback_tags()

    def rebuild_preferences(self, *, home_dir: Path | None = None) -> PreferenceProfile:
        """Recompute `.sound-agent/preferences.yaml` from SQLite reviews, pairs, habits & priors."""
        existing = self.get_preferences()
        bible = self.get_audio_bible()
        global_priors = load_cached_global_priors(home_dir)
        updated = rebuild_preference_profile(
            self.store,
            existing,
            global_priors=global_priors,
            genre_hint=bible.genre,
        )
        save_preferences(self.paths, updated)
        return updated

    def set_preferences_enabled(self, enabled: bool) -> PreferenceProfile:
        profile = self.get_preferences().model_copy(
            update={"enabled": enabled, "updated_at": utc_now_iso()}
        )
        save_preferences(self.paths, profile)
        return profile

    def toggle_preference_rule(self, rule_id: str, *, enabled: bool) -> PreferenceProfile:
        """Enable or disable a specific learned rule (persisted across future rebuilds)."""
        profile = self.get_preferences()
        disabled = set(profile.disabled_rule_ids)
        if enabled:
            disabled.discard(rule_id)
        else:
            disabled.add(rule_id)
        new_rules = [
            r.model_copy(update={"enabled": enabled, "updated_at": utc_now_iso()})
            if r.rule_id == rule_id
            else r
            for r in profile.learned_rules
        ]
        updated = profile.model_copy(
            update={
                "learned_rules": new_rules,
                "disabled_rule_ids": sorted(disabled),
                "updated_at": utc_now_iso(),
            }
        )
        save_preferences(self.paths, updated)
        return updated

    def pin_preference_rule(self, rule_id: str, *, pinned: bool) -> PreferenceProfile:
        """Pin or unpin a learned rule to protect it from recency decay."""
        profile = self.get_preferences()
        pinned_ids = set(profile.pinned_rule_ids)
        disabled = set(profile.disabled_rule_ids)
        if pinned:
            pinned_ids.add(rule_id)
            disabled.discard(rule_id)
        else:
            pinned_ids.discard(rule_id)
        new_rules = [
            r.model_copy(
                update={
                    "pinned": pinned,
                    "enabled": True if pinned else r.enabled,
                    "updated_at": utc_now_iso(),
                }
            )
            if r.rule_id == rule_id
            else r
            for r in profile.learned_rules
        ]
        updated = profile.model_copy(
            update={
                "learned_rules": new_rules,
                "pinned_rule_ids": sorted(pinned_ids),
                "disabled_rule_ids": sorted(disabled),
                "updated_at": utc_now_iso(),
            }
        )
        save_preferences(self.paths, updated)
        return updated

    def reset_preferences(self, *, clear_history: bool = False) -> PreferenceProfile:
        """Reset active learned rules & overrides (optionally clearing pair/habit history too)."""
        if clear_history:
            self.store.clear_preference_learning_history()
            fresh = PreferenceProfile(enabled=True, updated_at=utc_now_iso())
            save_preferences(self.paths, fresh)
            return fresh

        current = self.get_preferences()
        # Disable all currently learned rules and clear pins so user starts clean without losing DB
        all_ids = sorted({*current.disabled_rule_ids, *(r.rule_id for r in current.learned_rules)})
        new_rules = [
            r.model_copy(update={"enabled": False, "pinned": False, "updated_at": utc_now_iso()})
            for r in current.learned_rules
        ]
        updated = current.model_copy(
            update={
                "learned_rules": new_rules,
                "disabled_rule_ids": all_ids,
                "pinned_rule_ids": [],
                "updated_at": utc_now_iso(),
            }
        )
        save_preferences(self.paths, updated)
        return updated

    def promote_preference_rule_to_bible(self, rule_id: str) -> dict[str, Any]:
        """Promote a learned preference rule into Git-tracked `.sound-agent/audio-bible.yaml`."""
        profile = self.get_preferences()
        target = next((r for r in profile.learned_rules if r.rule_id == rule_id), None)
        if target is None:
            raise KeyError(f"Preference rule '{rule_id}' not found.")
        bible = self.get_audio_bible()
        updates = promote_rule_to_bible_updates(target, bible)
        if updates:
            bible = self.update_audio_bible(**updates)
        updated_profile = self.pin_preference_rule(rule_id, pinned=True)
        return {
            "promoted_rule_id": rule_id,
            "audio_bible": bible.model_dump(mode="json"),
            "preferences": updated_profile.model_dump(mode="json"),
        }

    def update_hub_config(
        self,
        *,
        enabled: bool | None = None,
        hub_url: str | None = None,
        share_anonymous_signals: bool | None = None,
        share_generated_audio_for_training: bool | None = None,
        auto_sync: bool | None = None,
    ) -> ProjectConfig:
        """Update Global Preference Hub sync & privacy settings in `.sound-agent/config.yaml`."""
        config = self.get_config()
        updates: dict[str, Any] = {}
        if enabled is not None:
            updates["enabled"] = enabled
        if hub_url is not None:
            cleaned = hub_url.strip().rstrip("/")
            if cleaned and not cleaned.startswith(("http://", "https://")):
                raise ValueError("hub_url must be empty or start with http:// or https://")
            updates["hub_url"] = cleaned
        if share_anonymous_signals is not None:
            updates["share_anonymous_signals"] = share_anonymous_signals
        if share_generated_audio_for_training is not None:
            updates["share_generated_audio_for_training"] = share_generated_audio_for_training
        if auto_sync is not None:
            updates["auto_sync"] = auto_sync
        if updates:
            new_hub = config.hub.model_copy(update=updates)
            config = config.model_copy(update={"hub": new_hub})
            save_project_config(self.paths, config)
        return config

    def sync_hub(
        self,
        *,
        home_dir: Path | None = None,
        http_client: Any | None = None,
    ) -> dict[str, Any]:
        """Push anonymized outbox events to Hub and refresh cached Global Priors."""
        config = self.get_config()
        res = sync_with_hub(
            self.store,
            config,
            home_dir=home_dir,
            http_client=http_client,
        )
        if res.get("priors_updated"):
            self.rebuild_preferences(home_dir=home_dir)
        return res

    def export_telemetry_bundle(
        self,
        *,
        include_synced: bool = True,
        out_path: Path | None = None,
        home_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Export anonymized `sync_outbox` telemetry into a portable Hub-compatible JSON bundle."""
        return build_telemetry_bundle(
            self.store,
            project_root=self.paths.root,
            home_dir=home_dir,
            include_synced=include_synced,
            out_path=out_path,
        )

    def import_global_priors(
        self,
        priors_path: Path,
        *,
        home_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Install a merged Global Priors JSON snapshot offline and refresh project preferences."""
        res = import_priors_snapshot_file(priors_path, home_dir=home_dir)
        self.rebuild_preferences(home_dir=home_dir)
        return res

    def update_audio_bible(
        self,
        *,
        project_name: str | None = None,
        genre: str | None = None,
        tone_keywords: list[str] | None = None,
        materials_and_instruments: list[str] | None = None,
        attack_and_reverb_notes: str | None = None,
        forbidden_elements: list[str] | None = None,
        default_output_dir: str | None = None,
        default_preset: str | None = None,
    ) -> AudioBible:
        bible = self.get_audio_bible()
        updates: dict[str, Any] = {}
        if project_name is not None and project_name.strip():
            updates["project_name"] = project_name.strip()
        if genre is not None:
            updates["genre"] = genre
        if tone_keywords is not None:
            updates["tone_keywords"] = tone_keywords
        if materials_and_instruments is not None:
            updates["materials_and_instruments"] = materials_and_instruments
        if attack_and_reverb_notes is not None:
            updates["attack_and_reverb_notes"] = attack_and_reverb_notes
        if forbidden_elements is not None:
            updates["forbidden_elements"] = forbidden_elements
        if default_output_dir is not None:
            updates["default_output_dir"] = default_output_dir
        if default_preset is not None:
            get_preset(default_preset)  # Validate preset exists
            updates["default_preset"] = default_preset

        if updates:
            updates["revision"] = bible.revision + 1
            updates["updated_at"] = utc_now_iso()
            bible = bible.model_copy(update=updates)
            save_audio_bible(self.paths, bible)
        return bible

    def assert_provider_allowed(self, capabilities: ProviderCapabilities) -> None:
        """Enforce project's commercial_only policy before calling any generation provider."""
        config = self.get_config()
        CommercialPolicyGuard(commercial_only=config.commercial_only).assert_allowed(capabilities)

    def ingest_audio(
        self,
        src_path: Path,
        *,
        set_slug: str,
        asset_slug: str,
        set_description: str = "",
        set_display_name: str = "",
        display_name: str = "",
        role: str | None = None,
        preset_id: str | None = None,
        default_rel_path: str | None = None,
        prompt: str | None = None,
        provider_id: str = "local_ingest",
        model_id: str | None = None,
        license_id: str = "user_provided",
        commercial_cleared: bool = True,
        terms_url: str | None = None,
        terms_checked_at: str | None = None,
        edit_params: dict[str, Any] | None = None,
        candidate_group_id: str | None = None,
        sound_category: str | None = None,
        warm_preview: bool = True,
    ) -> tuple[VersionRecord, QAReport]:
        """Ingest a local raw audio file verbatim as an immutable version + run QA."""
        bible = self.get_audio_bible()
        config = self.get_config()

        if config.commercial_only:
            caps = ProviderCapabilities(
                provider_id=provider_id,
                model_id=model_id or provider_id,
                modalities=("sfx", "bgm", "ambience"),
                max_duration_sec=600.0,
                supports_batch=False,
                supports_reference=False,
                default_output_codec=src_path.suffix.lstrip(".") or "wav",
                license_id=license_id,
                commercial_cleared=commercial_cleared,
                terms_url=terms_url or "",
            )
            CommercialPolicyGuard(commercial_only=True).assert_allowed(caps)

        effective_preset_id = preset_id or bible.default_preset
        preset = get_preset(effective_preset_id)
        effective_role = role or preset.role
        rel_export_path = (
            default_rel_path or f"{preset.default_subdir}/{asset_slug}.{preset.format}"
        )

        sound_set = self.store.get_or_create_set(
            set_slug,
            description=set_description,
            display_name=set_display_name,
        )
        asset = self.store.get_or_create_asset(
            set_id=sound_set.id,
            slug=asset_slug,
            role=effective_role,
            default_rel_path=rel_export_path,
        )

        seq_num = self.store.next_version_seq(asset.id)
        version_id = f"{asset.slug}@v{seq_num}"
        ext = src_path.suffix.lower() or ".wav"
        dest_rel = Path("workspace") / asset.slug / f"v{seq_num}_raw{ext}"
        dest_abs = self.paths.agent_dir / dest_rel

        ingest_raw_bytes(src_path, dest_abs)
        file_sha = sha256_file(dest_abs)

        probe, qa_report = inspect_audio_file(
            dest_abs,
            version_id=version_id,
            role=asset.role,
            preset=preset,
            inherited_clipping_warning=False,
        )

        eff_category = sound_category or classify_sound_category(
            prompt, role=asset.role, set_slug=set_slug
        )
        version = VersionRecord(
            id=version_id,
            asset_id=asset.id,
            parent_version_id=None,
            seq_num=seq_num,
            kind="raw",
            display_name=" ".join(display_name.strip().split())[:100],
            rel_path=dest_rel.as_posix(),
            sha256=file_sha,
            codec=probe.codec if probe else "unknown",
            channels=probe.channels if probe else 0,
            sample_rate=probe.sample_rate if probe else 0,
            bit_depth=probe.bit_depth if probe else None,
            duration_ms=probe.duration_ms if probe else 0,
            preset_id=preset.preset_id,
            preset_revision=preset.revision,
            bible_revision=str(bible.revision),
            prompt=prompt,
            provider_id=provider_id,
            model_id=model_id,
            license_id=license_id,
            commercial_cleared=commercial_cleared,
            terms_url=terms_url,
            terms_checked_at=terms_checked_at or utc_now_iso(),
            edit_params=dict(edit_params or {}),
            candidate_group_id=candidate_group_id,
            sound_category=eff_category,
            review_status="unreviewed",
            created_at=utc_now_iso(),
        )

        stored_ver = self.store.insert_version(version)
        self.store.insert_qa_report(qa_report)
        if qa_report.decode_verified and not qa_report.is_all_silent:
            try:
                emb = extract_acoustic_32d_from_file(dest_abs)
                self.store.upsert_audio_embedding(
                    version_id=stored_ver.id,
                    model_key=emb.model_key,
                    dim=emb.dim,
                    vector_blob=vector_to_blob(emb.vector),
                )
            except Exception:
                pass
        if warm_preview and qa_report.decode_verified:
            warm_playback_caches(dest_abs)
        self.store.write_manifest_snapshot(self.paths.manifest)
        return stored_ver, qa_report

    def inspect_qa(
        self,
        version_id: str,
        *,
        preset_id: str | None = None,
    ) -> QAReport:
        """Re-run QA inspection on an existing version and store the fresh report."""
        version = self.store.get_version(version_id)
        asset = self.store.get_asset(version.asset_id)
        file_abs = self.paths.agent_dir / version.rel_path

        effective_preset_id = preset_id or version.preset_id
        preset: AudioPreset | None = (
            get_preset(effective_preset_id) if effective_preset_id else None
        )
        inherited_clipping = self.store.has_ancestor_clipping_warning(version.parent_version_id)

        _, report = inspect_audio_file(
            file_abs,
            version_id=version.id,
            role=asset.role,
            preset=preset,
            inherited_clipping_warning=inherited_clipping,
        )
        self.store.insert_qa_report(report)
        self.store.write_manifest_snapshot(self.paths.manifest)
        return report

    def process_audio(
        self,
        version_id: str,
        options: ProcessOptions,
        *,
        display_name: str = "",
        auto_game_spec: bool = False,
    ) -> tuple[VersionRecord, QAReport]:
        """Create a non-destructive derived child version with DSP edits + verified QA."""
        parent = self.store.get_version(version_id)
        asset = self.store.get_asset(parent.asset_id)
        bible = self.get_audio_bible()

        target_preset_id = options.preset_id or parent.preset_id
        preset: AudioPreset | None = get_preset(target_preset_id) if target_preset_id else None
        ext = f".{preset.format}" if preset is not None else ".wav"

        seq_num = self.store.next_version_seq(asset.id)
        new_version_id = f"{asset.slug}@v{seq_num}"
        dest_rel = Path("workspace") / asset.slug / f"v{seq_num}_derived{ext}"
        dest_abs = self.paths.agent_dir / dest_rel
        parent_abs = self.paths.agent_dir / parent.rel_path

        applied_params = process_audio_file(
            parent_abs,
            dest_abs,
            options,
            preset=preset,
        )
        if auto_game_spec:
            applied_params["auto_game_spec"] = True
        file_sha = sha256_file(dest_abs)

        # Propagate clipping suspicion from parent/ancestors (gain reduction never repairs clipping)
        inherited_clipping = self.store.has_ancestor_clipping_warning(parent.id)

        probe, qa_report = inspect_audio_file(
            dest_abs,
            version_id=new_version_id,
            role=asset.role,
            preset=preset,
            inherited_clipping_warning=inherited_clipping,
        )

        eff_display = " ".join(display_name.strip().split())[:100]
        if not eff_display and parent.display_name:
            base_lbl = parent.display_name.strip()
            if base_lbl.startswith("[게임규격]"):
                base_lbl = base_lbl[len("[게임규격]") :].strip()
            for sep in (" · 게임규격", " (수정"):
                if sep in base_lbl:
                    base_lbl = base_lbl.split(sep, 1)[0].strip()
            eff_display = f"{base_lbl} (수정 v{seq_num})"[:100]

        derived_version = VersionRecord(
            id=new_version_id,
            asset_id=asset.id,
            parent_version_id=parent.id,
            seq_num=seq_num,
            kind="derived",
            display_name=eff_display,
            rel_path=dest_rel.as_posix(),
            sha256=file_sha,
            codec=probe.codec if probe else "unknown",
            channels=probe.channels if probe else 0,
            sample_rate=probe.sample_rate if probe else 0,
            bit_depth=probe.bit_depth if probe else None,
            duration_ms=probe.duration_ms if probe else 0,
            preset_id=preset.preset_id if preset else parent.preset_id,
            preset_revision=preset.revision if preset else parent.preset_revision,
            bible_revision=str(bible.revision),
            prompt=parent.prompt,
            provider_id=parent.provider_id,
            model_id=parent.model_id,
            license_id=parent.license_id,
            commercial_cleared=parent.commercial_cleared,
            terms_url=parent.terms_url,
            terms_checked_at=parent.terms_checked_at,
            edit_params=applied_params,
            candidate_group_id=parent.candidate_group_id,
            sound_category=parent.sound_category,
            review_status="unreviewed",  # Never inherits parent's approval
            created_at=utc_now_iso(),
        )

        stored_ver = self.store.insert_version(derived_version)
        self.store.insert_qa_report(qa_report)
        if qa_report.decode_verified and not qa_report.is_all_silent:
            try:
                emb = extract_acoustic_32d_from_file(dest_abs)
                self.store.upsert_audio_embedding(
                    version_id=stored_ver.id,
                    model_key=emb.model_key,
                    dim=emb.dim,
                    vector_blob=vector_to_blob(emb.vector),
                )
            except Exception:
                pass
        if qa_report.decode_verified:
            warm_playback_caches(dest_abs)
        self.store.write_manifest_snapshot(self.paths.manifest)
        return stored_ver, qa_report

    def rename_set(self, set_slug: str, display_name: str) -> dict[str, Any]:
        rec = self.store.rename_set(set_slug, display_name)
        self.store.write_manifest_snapshot(self.paths.manifest)
        return rec.model_dump(mode="json")

    def rename_version(self, version_id: str, display_name: str) -> dict[str, Any]:
        rec = self.store.rename_version(version_id, display_name)
        self.store.write_manifest_snapshot(self.paths.manifest)
        return rec.model_dump(mode="json")

    def list_versions(
        self,
        *,
        set_slug: str | None = None,
        asset_slug: str | None = None,
    ) -> dict[str, Any]:
        return self.store.build_tree_snapshot(set_slug=set_slug, asset_slug=asset_slug)

    def _cleanup_workspace_files(self, rel_paths: list[str]) -> int:
        """Delete workspace audio/spectrogram files strictly inside `.sound-agent/workspace/`."""
        workspace_root = self.paths.workspace.resolve()
        removed = 0
        candidate_dirs: set[Path] = set()
        for rel in rel_paths:
            if not rel:
                continue
            abs_path = (self.paths.agent_dir / rel).resolve()
            try:
                abs_path.relative_to(workspace_root)
            except ValueError:
                continue
            if abs_path.is_file():
                try:
                    abs_path.unlink()
                    removed += 1
                    candidate_dirs.add(abs_path.parent)
                except OSError:
                    pass
            # Also remove lightweight playback preview & waveform JSON sidecar caches
            if abs_path.parent.is_dir():
                for pat in (f"{abs_path.stem}.preview.*", f"{abs_path.stem}.wf*.json"):
                    for sidecar in abs_path.parent.glob(pat):
                        if sidecar.is_file():
                            try:
                                sidecar.unlink()
                                candidate_dirs.add(sidecar.parent)
                            except OSError:
                                pass
        for folder in sorted(candidate_dirs, key=lambda p: len(p.parts), reverse=True):
            if folder != workspace_root:
                try:
                    folder.rmdir()
                except OSError:
                    pass
        return removed

    def delete_version(self, version_id: str) -> dict[str, Any]:
        """Delete a single version from workspace & SQLite (never touches exported game files)."""
        res = self.store.delete_version(version_id)
        files_deleted = self._cleanup_workspace_files(res.get("removed_rel_paths") or [])
        self.store.write_manifest_snapshot(self.paths.manifest)
        return {
            "version_id": version_id,
            "deleted_version_ids": res["deleted_version_ids"],
            "deleted_count": res["deleted_count"],
            "files_deleted": files_deleted,
            "pruned_asset": res["pruned_asset"],
            "pruned_set": res["pruned_set"],
        }

    def delete_set(self, set_slug: str) -> dict[str, Any]:
        """Delete an entire sound set and all its workspace files (never touches exported files)."""
        res = self.store.delete_set(set_slug)
        files_deleted = self._cleanup_workspace_files(res.get("removed_rel_paths") or [])
        self.store.write_manifest_snapshot(self.paths.manifest)
        return {
            "set_slug": set_slug,
            "deleted_version_ids": res["deleted_version_ids"],
            "deleted_count": res["deleted_count"],
            "files_deleted": files_deleted,
        }

    def _workspace_total_bytes(self) -> int:
        root = self.paths.workspace
        if not root.is_dir():
            return 0
        total = 0
        for p in root.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def cleanup_rejected_versions(self) -> dict[str, Any]:
        """Bulk-delete rejected draft versions & files (preserving anchors & exports)."""
        snapshot = self.store.build_tree_snapshot()
        anchored_ids = {a.version_id for a in self.store.list_reference_anchors()}
        target_ids: list[str] = []
        skipped_protected = 0

        for s in snapshot.get("sets", []):
            for a in s.get("assets", []):
                for v in a.get("versions", []):
                    if v.get("review_status") != "rejected":
                        continue
                    vid = str(v["id"])
                    if vid in anchored_ids or bool(v.get("exports")):
                        skipped_protected += 1
                        continue
                    target_ids.append(vid)

        before_bytes = self._workspace_total_bytes()
        deleted_version_ids: list[str] = []
        files_deleted = 0
        for vid in target_ids:
            try:
                res = self.delete_version(vid)
                deleted_version_ids.extend(res.get("deleted_version_ids") or [])
                files_deleted += int(res.get("files_deleted") or 0)
            except KeyError:
                # Already pruned alongside a child/parent version
                continue

        after_bytes = self._workspace_total_bytes()
        freed_bytes = max(0, before_bytes - after_bytes)
        return {
            "deleted_version_ids": deleted_version_ids,
            "deleted_count": len(deleted_version_ids),
            "files_deleted": files_deleted,
            "freed_bytes": freed_bytes,
            "skipped_protected": skipped_protected,
        }

    def build_approved_zip_bundle(self) -> tuple[bytes, int, list[str]]:
        """Package all approved versions + COMPLIANCE_REPORT.md into a ready-to-import ZIP."""
        snapshot = self.store.build_tree_snapshot()
        bible = self.get_audio_bible()
        config = self.get_config()
        base_out = (bible.default_output_dir or config.default_output_dir or "Assets/Audio").strip(
            "/"
        )

        buf = io.BytesIO()
        included_paths: list[str] = []
        seen_arcnames: set[str] = set()
        approved_count = 0

        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for s in snapshot.get("sets", []):
                for a in s.get("assets", []):
                    default_rel = str(a.get("default_rel_path") or "").lstrip("/")
                    for v in a.get("versions", []):
                        if v.get("review_status") != "approved":
                            continue
                        src_abs = (self.paths.agent_dir / str(v["rel_path"])).resolve()
                        if not src_abs.is_file():
                            continue
                        ext = src_abs.suffix.lower() or ".wav"
                        if default_rel:
                            rel_p = Path(default_rel).with_suffix(ext)
                            arc = f"{base_out}/{rel_p.as_posix()}"
                        else:
                            arc = f"{base_out}/{a['slug']}_v{v['seq_num']}{ext}"
                        if arc in seen_arcnames:
                            p = Path(arc)
                            arc = f"{p.parent.as_posix()}/{p.stem}_v{v['seq_num']}{p.suffix}"
                        seen_arcnames.add(arc)
                        zf.write(src_abs, arcname=arc)
                        included_paths.append(arc)
                        approved_count += 1

            report_md = self.export_compliance_report(fmt="md")
            zf.writestr("COMPLIANCE_REPORT.md", report_md.encode("utf-8"))
            readme = (
                f"CueCraft Studio — Approved Game Audio Bundle\n"
                f"Project: {bible.project_name}\n"
                f"Approved Audio Assets: {approved_count}\n"
                f"Generated At: {utc_now_iso()}\n\n"
                f"Import Guide:\n"
                f"- Unity / Unreal / Godot: Drag '{base_out}/' directly into your project.\n"
                f"- Commercial Provenance: See COMPLIANCE_REPORT.md for SHA-256 & licenses.\n"
            )
            zf.writestr("README_IMPORT.txt", readme.encode("utf-8"))

        return buf.getvalue(), approved_count, included_paths

    def review_version(
        self,
        version_id: str,
        *,
        approve: bool,
        note: str = "",
        tags: list[str] | None = None,
        home_dir: Path | None = None,
    ) -> tuple[VersionRecord, QAReport | None]:
        """Explicitly mark a version approved/rejected and update closed-loop preference memory."""
        updated_ver, qa, _ = self.review_version_with_learning(
            version_id,
            approve=approve,
            note=note,
            tags=tags,
            home_dir=home_dir,
        )
        return updated_ver, qa

    def review_version_with_learning(
        self,
        version_id: str,
        *,
        approve: bool,
        note: str = "",
        tags: list[str] | None = None,
        home_dir: Path | None = None,
    ) -> tuple[VersionRecord, QAReport | None, dict[str, Any]]:
        """Record approve/reject review + structured tags and update project preference profile."""
        validated_tags = validate_feedback_tags(tags)
        qa = self.store.get_latest_qa_report(version_id)
        warnings = list(qa.warnings) if qa else []
        status = "approved" if approve else "rejected"
        updated_ver, _ = self.store.record_review(
            version_id=version_id,
            status=status,
            note=note,
            tags=validated_tags,
            warnings_at_review=warnings,
        )
        game_prof = self.get_game_profile()
        updated_profile, learning_summary = record_review_learning_signals(
            self.store,
            project_root=self.paths.root,
            bible=self.get_audio_bible(),
            config=self.get_config(),
            version=updated_ver,
            qa=qa,
            approve=approve,
            tags=validated_tags,
            existing_profile=self.get_preferences(),
            style_bucket_key=game_prof.style_bucket_key if game_prof else "",
            home_dir=home_dir,
        )
        save_preferences(self.paths, updated_profile)
        self.store.write_manifest_snapshot(self.paths.manifest)
        return updated_ver, qa, learning_summary

    def add_reference_anchor(self, version_id: str, *, note: str = "") -> ReferenceAnchorRecord:
        """Pin a version as a golden reference anchor for texture similarity ranking."""
        ver = self.store.get_version(version_id)
        asset = self.store.get_asset(ver.asset_id)
        mod = modality_from_role(asset.role)
        # Ensure 32D embedding exists for the anchor
        if self.store.get_audio_embedding(ver.id, "acoustic_32d_v1") is None:
            audio_abs = (self.paths.agent_dir / ver.rel_path).resolve()
            if audio_abs.is_file():
                emb = extract_acoustic_32d_from_file(audio_abs)
                self.store.upsert_audio_embedding(
                    version_id=ver.id,
                    model_key=emb.model_key,
                    dim=emb.dim,
                    vector_blob=vector_to_blob(emb.vector),
                )
        return self.store.add_reference_anchor(
            version_id=ver.id,
            modality=mod,
            sound_category=ver.sound_category or "general",
            note=note,
        )

    def remove_reference_anchor(self, version_id: str) -> bool:
        return self.store.remove_reference_anchor(version_id)

    def list_reference_anchors(
        self,
        *,
        modality: str | None = None,
        sound_category: str | None = None,
    ) -> list[ReferenceAnchorRecord]:
        return self.store.list_reference_anchors(modality=modality, sound_category=sound_category)

    def train_preference_models(
        self,
        *,
        modality: str = "sfx",
        sound_category: str | None = None,
    ) -> list[PreferenceModelRecord]:
        return train_and_store_preference_models(
            self.store, modality=modality, sound_category=sound_category
        )

    def list_preference_models(self) -> list[PreferenceModelRecord]:
        return self.store.list_preference_models()

    def export_preference_dataset(
        self,
        *,
        out_path: Path | None = None,
        modality: str | None = None,
        include_implicit: bool = True,
    ) -> dict[str, Any]:
        """Export active preference pairs as Step 4 DPO/LoRA training JSONL."""
        return export_dpo_preference_dataset(
            self.store,
            self.paths.agent_dir,
            out_path=out_path,
            modality=modality,
            include_implicit=include_implicit,
        )

    def export_asset(
        self,
        version_id: str,
        *,
        target_rel_path: str | None = None,
        preset_id: str | None = None,
        force: bool = False,
    ) -> ExportRecord:
        bible = self.get_audio_bible()
        config = self.get_config()
        output_dir = bible.default_output_dir or config.default_output_dir
        return export_approved_version(
            paths=self.paths,
            store=self.store,
            output_dir=output_dir,
            version_id=version_id,
            target_rel_path=target_rel_path,
            preset_id=preset_id,
            force=force,
        )

    def export_compliance_report(
        self,
        *,
        fmt: Literal["md", "json"] = "md",
        out_path: Path | None = None,
    ) -> str:
        bible = self.get_audio_bible()
        config = self.get_config()
        content = render_compliance_report(self.store, bible, config, fmt=fmt)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(content, encoding="utf-8")
        return content

    def record_adoption(
        self,
        *,
        set_slug: str | None = None,
        asset_slug: str | None = None,
        version_id: str | None = None,
        adopted_in_scene: bool,
        retained_7d: bool | None = None,
        work_seconds: int | None = None,
        notes: str = "",
    ) -> AdoptionLogRecord:
        set_id: str | None = None
        asset_id: str | None = None
        if version_id is not None:
            ver = self.store.get_version(version_id)
            asset = self.store.get_asset(ver.asset_id)
            asset_id = asset.id
            set_id = asset.set_id
        elif asset_slug is not None:
            asset = self.store.get_asset(asset_slug)
            asset_id = asset.id
            set_id = asset.set_id
        elif set_slug is not None:
            sound_set = self.store.get_or_create_set(set_slug)
            set_id = sound_set.id

        return self.store.record_adoption(
            set_id=set_id,
            asset_id=asset_id,
            version_id=version_id,
            adopted_in_scene=adopted_in_scene,
            retained_7d=retained_7d,
            work_seconds=work_seconds,
            notes=notes,
        )

    def get_budget_summary(self) -> BudgetSummary:
        config = self.get_config()
        return self.store.get_budget_summary(
            daily_limit_usd=config.budget.daily_limit_usd,
            session_limit_usd=config.budget.session_limit_usd,
            day_start_iso=utc_day_start_iso(),
        )

    def probe_worker_capabilities(
        self,
        *,
        http_client: Any | None = None,
        timeout_sec: float = 0.8,
    ) -> tuple[bool, set[str], set[str]]:
        """Fast probe of connected worker `/health` to discover available SFX/BGM AI models."""
        import httpx as _httpx

        cfg = self.get_config()
        url = f"{cfg.worker.worker_url.rstrip('/')}/health"
        try:
            if http_client is not None:
                resp = http_client.get(url, timeout=timeout_sec)
            else:
                resp = _httpx.get(url, timeout=timeout_sec)
            if resp.status_code != 200:
                return False, set(), set()
            data = resp.json() if isinstance(resp.json(), dict) else {}
            raw_sfx = data.get("ready_sfx_models")
            if raw_sfx is None:
                raw_sfx = data.get("sfx_models") or []
            raw_bgm = data.get("ready_bgm_models")
            if raw_bgm is None:
                raw_bgm = data.get("bgm_models") or []
            sfx_m = {str(x) for x in raw_sfx}
            bgm_m = {str(x) for x in raw_bgm}
            return True, sfx_m, bgm_m
        except Exception:
            return False, set(), set()

    def smart_estimate(
        self,
        *,
        prompt: str,
        count: int = 1,
        duration_sec: float | None = None,
        modality_override: Literal["sfx", "bgm", "ambience"] | None = None,
        provider_override: str | None = None,
        preset_id: str | None = None,
        set_slug: str | None = None,
        bpm: int | None = None,
        loop_crossfade_ms: float | None = None,
        oversample_factor: int | None = None,
        allow_paid_oversample: bool = False,
        quality_mode: Literal["ultra", "high", "fast"] | None = None,
        reference_version_id: str | None = None,
        use_pinned_anchor: bool = False,
        provider_instance: Any | None = None,
        http_client: Any | None = None,
    ) -> dict[str, Any]:
        """Auto-detect modality, model, preset & duration from the prompt and return a Quote."""
        worker_ok, sfx_models, bgm_models = self.probe_worker_capabilities(http_client=http_client)
        has_ranker = bool(self.list_preference_models()) or bool(
            (load_cached_global_priors() or {}).get("quality_weights")
        )
        route = route_prompt_automatically(
            prompt=prompt,
            game_profile=self.get_game_profile(),
            bible=self.get_audio_bible(),
            preferences=self.get_preferences(),
            worker_connected=worker_ok,
            worker_sfx_models=sfx_models,
            worker_bgm_models=bgm_models,
            duration_sec=duration_sec,
            modality_override=modality_override,
            provider_override=provider_override,
            preset_id=preset_id,
            set_slug=set_slug,
            bpm=bpm,
            loop_crossfade_ms=loop_crossfade_ms,
            oversample_factor=oversample_factor,
            quality_mode=quality_mode,
            has_learned_ranker=has_ranker,
        )

        user_display = " ".join(prompt.strip().split())[:80]
        if route["job_kind"] == "bgm":
            quote = self.estimate_bgm(
                prompt=route["enriched_prompt"],
                set_slug=route["set_slug"],
                display_name=user_display,
                count=max(1, min(5, count)),
                duration_sec=route["duration_sec"],
                bpm=route["bpm"],
                instrumental=True,
                loop_crossfade_ms=route["loop_crossfade_ms"],
                preset_id=route["preset_id"],
                provider_override=route["provider_key"],
                quality_mode=route["quality_mode"] or "ultra",
                oversample_factor=route["oversample_factor"],
                allow_paid_oversample=allow_paid_oversample,
                reference_version_id=reference_version_id,
                use_pinned_anchor=use_pinned_anchor,
                provider_instance=provider_instance,
                http_client=http_client,
            )
        else:
            quote = self.estimate_sfx(
                prompt=route["enriched_prompt"],
                set_slug=route["set_slug"],
                display_name=user_display,
                count=max(1, min(10, count)),
                duration_sec=route["duration_sec"],
                preset_id=route["preset_id"],
                provider_override=route["provider_key"],
                oversample_factor=route["oversample_factor"],
                allow_paid_oversample=allow_paid_oversample,
                provider_instance=provider_instance,
                http_client=http_client,
            )
        quote["auto_routing"] = route
        return quote

    def estimate_sfx(
        self,
        *,
        prompt: str,
        set_slug: str | None = None,
        display_name: str = "",
        count: int = 3,
        duration_sec: float = 1.5,
        preset_id: str | None = None,
        provider_override: str | None = None,
        export_subdir: str | None = None,
        oversample_factor: int = 1,
        allow_paid_oversample: bool = False,
        provider_instance: Any | None = None,
        http_client: Any | None = None,
    ) -> dict[str, Any]:
        return estimate_sfx_job(
            self,
            prompt=prompt,
            set_slug=set_slug,
            display_name=display_name,
            count=count,
            duration_sec=duration_sec,
            preset_id=preset_id,
            provider_override=provider_override,
            export_subdir=export_subdir,
            oversample_factor=oversample_factor,
            allow_paid_oversample=allow_paid_oversample,
            provider_instance=provider_instance,
            http_client=http_client,
        )

    def generate_sfx(
        self,
        *,
        quote_id: str,
        request_key: str | None = None,
        seed_base: int | None = None,
        provider_instance: Any | None = None,
        http_client: Any | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> JobRecord:
        return execute_sfx_job(
            self,
            quote_id=quote_id,
            request_key=request_key,
            seed_base=seed_base,
            provider_instance=provider_instance,
            http_client=http_client,
            progress_callback=progress_callback,
        )

    def get_job(self, job_id_or_quote_id: str) -> JobRecord:
        return self.store.get_job(job_id_or_quote_id)

    def list_jobs(self, limit: int = 30) -> list[JobRecord]:
        return self.store.list_jobs(limit=limit)

    def estimate_bgm(
        self,
        *,
        prompt: str,
        set_slug: str | None = None,
        display_name: str = "",
        count: int = 1,
        duration_sec: float = 36.0,
        bpm: int | None = None,
        instrumental: bool = True,
        loop_crossfade_ms: float | None = None,
        preset_id: str = "bgm_master_wav",
        provider_override: str | None = None,
        export_subdir: str | None = None,
        quality_mode: Literal["ultra", "high", "fast"] = "ultra",
        oversample_factor: int = 1,
        allow_paid_oversample: bool = False,
        task_type: Literal["text2music", "cover", "repaint"] = "text2music",
        reference_version_id: str | None = None,
        use_pinned_anchor: bool = False,
        source_version_id: str | None = None,
        audio_cover_strength: float = 0.72,
        repainting_start_sec: float | None = None,
        repainting_end_sec: float | None = None,
        provider_instance: Any | None = None,
        http_client: Any | None = None,
    ) -> dict[str, Any]:
        return estimate_bgm_job(
            self,
            prompt=prompt,
            set_slug=set_slug,
            display_name=display_name,
            count=count,
            duration_sec=duration_sec,
            bpm=bpm,
            instrumental=instrumental,
            loop_crossfade_ms=loop_crossfade_ms,
            preset_id=preset_id,
            provider_override=provider_override,
            export_subdir=export_subdir,
            quality_mode=quality_mode,
            oversample_factor=oversample_factor,
            allow_paid_oversample=allow_paid_oversample,
            task_type=task_type,
            reference_version_id=reference_version_id,
            use_pinned_anchor=use_pinned_anchor,
            source_version_id=source_version_id,
            audio_cover_strength=audio_cover_strength,
            repainting_start_sec=repainting_start_sec,
            repainting_end_sec=repainting_end_sec,
            provider_instance=provider_instance,
            http_client=http_client,
        )

    def generate_bgm(
        self,
        *,
        quote_id: str,
        request_key: str | None = None,
        seed_base: int | None = None,
        provider_instance: Any | None = None,
        http_client: Any | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> JobRecord:
        return execute_bgm_job(
            self,
            quote_id=quote_id,
            request_key=request_key,
            seed_base=seed_base,
            provider_instance=provider_instance,
            http_client=http_client,
            progress_callback=progress_callback,
        )

    def _resolve_set_slug_for_asset(self, asset_slug: str) -> str:
        snap = self.store.build_tree_snapshot(asset_slug=asset_slug)
        sets = snap.get("sets") or []
        if sets:
            return str(sets[0]["slug"])
        return asset_slug

    def remaster_bgm_version(
        self,
        version_id: str,
        *,
        quality_mode: Literal["ultra", "high", "fast"] = "ultra",
        audio_cover_strength: float = 0.72,
        prompt_override: str | None = None,
        provider_instance: Any | None = None,
        http_client: Any | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> JobRecord:
        """Remaster an existing BGM draft into XL-SFT studio quality while preserving melody."""
        ver = self.store.get_version(version_id)
        asset = self.store.get_asset(ver.asset_id)
        set_slug = self._resolve_set_slug_for_asset(asset.slug)
        dur_sec = max(4.0, min(300.0, round(float(ver.duration_ms or 30000) / 1000.0, 2)))
        eff_prompt = (
            (prompt_override or "").strip() or ver.prompt or ver.display_name or asset.slug
        )
        base_disp = (ver.display_name or asset.slug).strip()
        quote = self.estimate_bgm(
            prompt=eff_prompt,
            set_slug=set_slug,
            display_name=f"{base_disp} (XL-SFT 리마스터)"[:80],
            count=1,
            duration_sec=dur_sec,
            instrumental=True,
            preset_id="bgm_master_wav",
            quality_mode=quality_mode,
            oversample_factor=1,
            allow_paid_oversample=True,
            task_type="cover",
            source_version_id=ver.id,
            audio_cover_strength=max(0.15, min(1.0, float(audio_cover_strength))),
            provider_instance=provider_instance,
            http_client=http_client,
        )
        return self.generate_bgm(
            quote_id=quote["quote_id"],
            provider_instance=provider_instance,
            http_client=http_client,
            progress_callback=progress_callback,
        )

    def repaint_bgm_section(
        self,
        version_id: str,
        *,
        start_sec: float,
        end_sec: float,
        prompt_override: str | None = None,
        quality_mode: Literal["ultra", "high", "fast"] = "ultra",
        provider_instance: Any | None = None,
        http_client: Any | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> JobRecord:
        """Re-compose only a selected time range [start_sec, end_sec] of an existing BGM."""
        ver = self.store.get_version(version_id)
        asset = self.store.get_asset(ver.asset_id)
        set_slug = self._resolve_set_slug_for_asset(asset.slug)
        dur_sec = max(4.0, min(300.0, round(float(ver.duration_ms or 30000) / 1000.0, 2)))
        s_sec = max(0.0, float(start_sec))
        e_sec = min(dur_sec, float(end_sec))
        if e_sec - s_sec < 0.5:
            raise ValueError("리페인트 구간은 최소 0.5초 이상 선택해야 합니다.")
        eff_prompt = (
            (prompt_override or "").strip() or ver.prompt or ver.display_name or asset.slug
        )
        base_disp = (ver.display_name or asset.slug).strip()
        quote = self.estimate_bgm(
            prompt=eff_prompt,
            set_slug=set_slug,
            display_name=f"{base_disp} ({s_sec:.0f}~{e_sec:.0f}s 리페인트)"[:80],
            count=1,
            duration_sec=dur_sec,
            instrumental=True,
            preset_id="bgm_master_wav",
            quality_mode=quality_mode,
            oversample_factor=1,
            allow_paid_oversample=True,
            task_type="repaint",
            source_version_id=ver.id,
            repainting_start_sec=round(s_sec, 2),
            repainting_end_sec=round(e_sec, 2),
            provider_instance=provider_instance,
            http_client=http_client,
        )
        return self.generate_bgm(
            quote_id=quote["quote_id"],
            provider_instance=provider_instance,
            http_client=http_client,
            progress_callback=progress_callback,
        )

    def update_worker_config(
        self,
        *,
        mode: Literal["local", "remote", "api"] | None = None,
        worker_url: str | None = None,
        sfx_provider: str | None = None,
        bgm_provider: str | None = None,
    ) -> ProjectConfig:
        """Update `.sound-agent/config.yaml` worker routing (e.g. switch local -> Modal URL)."""
        config = self.get_config()
        updates: dict[str, Any] = {}
        if mode is not None:
            updates["mode"] = mode
        if worker_url is not None:
            cleaned = worker_url.strip().rstrip("/")
            if not cleaned.startswith(("http://", "https://")):
                raise ValueError("worker_url must start with http:// or https://")
            updates["worker_url"] = cleaned
        if sfx_provider is not None:
            updates["sfx_provider"] = sfx_provider
        if bgm_provider is not None:
            updates["bgm_provider"] = bgm_provider

        if updates:
            new_worker = config.worker.model_copy(update=updates)
            config = config.model_copy(update={"worker": new_worker})
            save_project_config(self.paths, config)
        return config

    # ---- Spectrogram QA ----

    def render_spectrogram(
        self,
        version_id: str,
        *,
        width: int = 1024,
        height: int = 384,
    ) -> dict[str, Any]:
        """Generate a frequency spectrogram PNG for a version and return spectral QA diagnostics."""
        version = self.store.get_version(version_id)
        asset = self.store.get_asset(version.asset_id)
        audio_abs = (self.paths.agent_dir / version.rel_path).resolve()

        safe_ver = version.id.replace("@", "_").replace("/", "_")
        spec_rel = Path("workspace") / asset.slug / f"{safe_ver}_spectrogram.png"
        spec_abs = self.paths.agent_dir / spec_rel
        render_spectrogram_png(audio_abs, spec_abs, width=width, height=height)

        qa = self.store.get_latest_qa_report(version.id)
        if qa is None:
            qa = self.inspect_qa(version.id)
        self.store.update_qa_spectrogram(qa.id, spec_rel.as_posix())
        self.store.write_manifest_snapshot(self.paths.manifest)

        return {
            "version_id": version.id,
            "spectrogram_path": str(spec_abs.resolve()),
            "spectrogram_rel_path": spec_rel.as_posix(),
            "peak_dbfs": qa.peak_dbfs,
            "true_peak_dbtp": qa.true_peak_dbtp,
            "lufs_i": qa.lufs_i,
            "crest_factor_db": qa.crest_factor_db,
            "band_energy_db": qa.band_energy_db,
            "warnings": qa.warnings,
        }
