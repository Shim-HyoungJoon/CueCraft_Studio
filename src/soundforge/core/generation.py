"""Generation orchestrator: prompt guardrails, quote, atomic budget reservation, partial batch."""

from __future__ import annotations

import base64
import inspect
import re
import tempfile
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np

from soundforge.core.dsp import warm_playback_caches
from soundforge.core.embeddings import (
    CLAP_MODEL_KEY,
    EmbeddingResult,
    extract_acoustic_32d_from_file,
    extract_dual_embeddings,
    l2_normalize,
    vector_to_blob,
    worker_supports_clap_embedding,
)
from soundforge.core.models import (
    AudioBible,
    BudgetSummary,
    CandidateGenerationResult,
    JobRecord,
    PreferenceProfile,
    ProcessOptions,
    PromptCompilationTrace,
    utc_now_iso,
)
from soundforge.core.preferences import (
    Modality,
    classify_sound_category,
    select_active_rules_for_generation,
)
from soundforge.core.presets import get_preset
from soundforge.core.qa import inspect_audio_file, sha256_file
from soundforge.core.ranker import RankableCandidate, rank_candidates_with_mmr
from soundforge.providers.base import (
    BaseAudioProvider,
    CommercialPolicyError,
    ProviderTimeoutUnknownError,
)
from soundforge.providers.registry import resolve_bgm_provider, resolve_sfx_provider


class PromptGuardrailError(ValueError):
    """Raised when a prompt violates Audio Bible forbidden elements (e.g. copyrighted names)."""


def utc_day_start_iso() -> str:
    """Return ISO-8601 UTC start of today (00:00:00Z) for daily budget calculations."""
    now = datetime.now(UTC)
    return now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()


def slugify_name(text: str) -> str:
    """Create a filesystem-safe slug from user text."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return cleaned[:48] or f"sfx_{uuid.uuid4().hex[:6]}"


BgmQualityMode = Literal["ultra", "high", "fast"]

_SFX_FOLEY_MATERIAL_TERMS: frozenset[str] = frozenset(
    {
        "iron",
        "steel",
        "metal",
        "forged",
        "blade",
        "sword",
        "stone",
        "rock",
        "glass",
        "water",
        "droplet",
        "leather",
        "paper",
        "sand",
        "gravel",
        "snow",
        "slime",
        "jelly",
        "gunshot",
        "footstep",
        "wood knock",
    }
)

_BGM_QUALITY_FLOOR_CUES: tuple[str, ...] = (
    "studio master quality",
    "wide stereo soundstage",
    "clean instrument separation",
    "balanced warm dynamics",
)

_BGM_DEFAULT_NEGATIVE_BASE: tuple[str, ...] = (
    "low quality",
    "muddy mix",
    "harsh distorted highs",
    "digital artifacts",
    "clipping",
    "mono",
    "lo-fi hiss",
    "muffled",
    "thin tinny sound",
)

_BGM_VOCAL_NEGATIVE_CUES: tuple[str, ...] = ("vocals", "singing", "speech")


def _emit_progress(
    progress_callback: Callable[[str, int, int], None] | None,
    stage_ko: str,
    done: int,
    total: int,
) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback(stage_ko, done, total)
    except Exception:
        pass


def _decode_inline_clap_embedding(clap_data: Any) -> EmbeddingResult | None:
    if not isinstance(clap_data, dict):
        return None
    raw_vec = clap_data.get("audio_embedding")
    if not raw_vec:
        return None
    try:
        vec = np.asarray(raw_vec, dtype=np.float32)
        if vec.ndim != 1 or vec.size == 0:
            return None
        ta = clap_data.get("text_alignment")
        return EmbeddingResult(
            model_key=str(clap_data.get("model_key") or CLAP_MODEL_KEY),
            dim=int(vec.size),
            vector=l2_normalize(vec),
            text_alignment=float(ta) if ta is not None else None,
        )
    except Exception:
        return None


def _load_version_audio_b64(service: Any, version_id: str | None) -> str | None:
    if not version_id:
        return None
    ver = service.store.get_version(version_id)
    audio_abs = (service.paths.agent_dir / ver.rel_path).resolve()
    if not audio_abs.is_file():
        return None
    return base64.b64encode(audio_abs.read_bytes()).decode("ascii")


def _call_provider_generate_bgm(
    provider: BaseAudioProvider,
    *,
    prompt: str,
    duration_sec: float,
    bpm: int | None,
    instrumental: bool,
    seed: int | None,
    negative_prompt: str | None,
    quality_mode: BgmQualityMode,
    task_type: str = "text2music",
    reference_audio_b64: str | None = None,
    src_audio_b64: str | None = None,
    audio_cover_strength: float = 0.72,
    repainting_start: float | None = None,
    repainting_end: float | None = None,
) -> Any:
    """Invoke provider.generate_bgm while remaining compatible with legacy mock signatures."""
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "duration_sec": duration_sec,
        "bpm": bpm,
        "instrumental": instrumental,
        "seed": seed,
    }
    optional_kwargs: dict[str, Any] = {
        "negative_prompt": negative_prompt,
        "quality_mode": quality_mode,
        "task_type": task_type,
        "reference_audio_b64": reference_audio_b64,
        "src_audio_b64": src_audio_b64,
        "audio_cover_strength": audio_cover_strength,
        "repainting_start": repainting_start,
        "repainting_end": repainting_end,
    }
    try:
        sig = inspect.signature(provider.generate_bgm)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        for key, val in optional_kwargs.items():
            if accepts_var_kw or key in params:
                kwargs[key] = val
    except (TypeError, ValueError):
        kwargs.update(optional_kwargs)
    return provider.generate_bgm(**kwargs)


def _is_musical_bible_item(item: str) -> bool:
    low = item.strip().lower()
    if not low:
        return False
    return not any(tok in low for tok in _SFX_FOLEY_MATERIAL_TERMS)


def compile_prompt_with_trace(
    user_prompt: str,
    bible: AudioBible,
    *,
    preferences: PreferenceProfile | None = None,
    modality: Modality = "sfx",
    category: str | None = None,
    instrumental: bool = True,
) -> PromptCompilationTrace:
    """Enforce Audio Bible guardrails and enrich prompt with style + learned preferences."""
    prompt_clean = user_prompt.strip()
    if not prompt_clean:
        raise ValueError("Prompt cannot be empty.")

    lower_prompt = prompt_clean.lower()
    # Explicit forbidden keyword check (ignore generic meta-rules like "copyrighted artist names")
    generic_meta = {
        "copyrighted artist names",
        "existing game ost titles",
        "real musician vocal imitations",
    }
    for rule in bible.forbidden_elements:
        norm = rule.strip().lower()
        if not norm or norm in generic_meta:
            continue
        if norm in lower_prompt:
            raise PromptGuardrailError(f"Prompt contains forbidden Audio Bible element: '{rule}'.")

    eff_category = category or classify_sound_category(
        prompt_clean,
        role=("bgm" if modality == "bgm" else ("ambience" if modality == "ambience" else "sfx_3d")),
    )

    selected = select_active_rules_for_generation(
        preferences,
        modality=modality,
        category=eff_category,
    )
    pos_cues: list[str] = selected["positive_cues"]
    neg_cues: list[str] = selected["negative_cues"]

    if modality == "bgm":
        # ACE-Step 1.5 performs best on natural comma-separated musical captions without
        # internal SFX labels (`|`, `envelope:`, `materials:`) or foley material noise.
        bible_parts: list[str] = []
        caption_segments: list[str] = [prompt_clean]
        seen_low = lower_prompt

        def _append_unique(text: str) -> None:
            nonlocal seen_low
            clean = text.strip().strip(",")
            if not clean:
                return
            if clean.lower() not in seen_low:
                caption_segments.append(clean)
                seen_low = f"{seen_low}, {clean.lower()}"

        if bible.genre.strip():
            bible_parts.append(bible.genre.strip())
            _append_unique(f"{bible.genre.strip()} soundtrack")
        if bible.tone_keywords:
            clean_tones = [t.strip() for t in bible.tone_keywords if t.strip()]
            if clean_tones:
                bible_parts.append(", ".join(clean_tones))
                for t in clean_tones:
                    _append_unique(t)
        if bible.materials_and_instruments:
            musical_insts = [
                m.strip() for m in bible.materials_and_instruments if _is_musical_bible_item(m)
            ]
            if musical_insts:
                bible_parts.append(", ".join(musical_insts))
                for inst in musical_insts:
                    _append_unique(inst)
        for cue in pos_cues:
            _append_unique(cue)
        for floor_cue in _BGM_QUALITY_FLOOR_CUES:
            _append_unique(floor_cue)
        if instrumental and "instrumental" not in seen_low:
            _append_unique("instrumental")

        compiled = ", ".join(caption_segments)

        neg_items: list[str] = []
        neg_seen: set[str] = set()
        default_neg = list(_BGM_DEFAULT_NEGATIVE_BASE)
        if instrumental:
            default_neg.extend(_BGM_VOCAL_NEGATIVE_CUES)
        for item in [*neg_cues, *default_neg]:
            clean_item = item.strip()
            if clean_item and clean_item.lower() not in neg_seen:
                neg_seen.add(clean_item.lower())
                neg_items.append(clean_item)
        neg_prompt = ", ".join(neg_items) if neg_items else None

        return PromptCompilationTrace(
            base_prompt=prompt_clean,
            compiled_prompt=compiled,
            negative_prompt=neg_prompt,
            sound_category=eff_category,
            bible_parts=bible_parts,
            local_rules_applied=selected["local_rules_applied"],
            global_rules_applied=selected["global_rules_applied"],
            disabled_rule_ids=selected["disabled_rule_ids"],
            recipe_deltas=selected["recipe_deltas"],
            recommended_engine_hint=selected["recommended_engine_hint"],
        )

    bible_parts = []
    if bible.genre:
        bible_parts.append(f"genre: {bible.genre}")
    if bible.tone_keywords:
        bible_parts.append(f"tone: {', '.join(bible.tone_keywords)}")
    if bible.materials_and_instruments:
        bible_parts.append(f"materials: {', '.join(bible.materials_and_instruments)}")
    if bible.attack_and_reverb_notes:
        bible_parts.append(f"envelope: {bible.attack_and_reverb_notes}")

    style_parts = list(bible_parts)
    if pos_cues:
        style_parts.append(f"learned_style: {', '.join(pos_cues)}")

    compiled = f"{prompt_clean} | " + "; ".join(style_parts) if style_parts else prompt_clean
    neg_prompt = ", ".join(neg_cues) if neg_cues else None

    return PromptCompilationTrace(
        base_prompt=prompt_clean,
        compiled_prompt=compiled,
        negative_prompt=neg_prompt,
        sound_category=eff_category,
        bible_parts=bible_parts,
        local_rules_applied=selected["local_rules_applied"],
        global_rules_applied=selected["global_rules_applied"],
        disabled_rule_ids=selected["disabled_rule_ids"],
        recipe_deltas=selected["recipe_deltas"],
        recommended_engine_hint=selected["recommended_engine_hint"],
    )


def compile_sfx_prompt(
    user_prompt: str,
    bible: AudioBible,
    *,
    preferences: PreferenceProfile | None = None,
    modality: Modality = "sfx",
    category: str | None = None,
) -> str:
    """Enforce Audio Bible guardrails and enrich prompt with project + learned style."""
    return compile_prompt_with_trace(
        user_prompt,
        bible,
        preferences=preferences,
        modality=modality,
        category=category,
    ).compiled_prompt


def estimate_sfx_job(
    service: Any,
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
    provider_instance: BaseAudioProvider | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Compute a dry-run cost/call quote without invoking any external audio generation."""
    if oversample_factor < 1 or oversample_factor > 3:
        raise ValueError("oversample_factor must be between 1 and 3.")
    total_calls = count * oversample_factor
    if total_calls > 10:
        raise ValueError(
            f"count ({count}) * oversample_factor ({oversample_factor}) = {total_calls} "
            "exceeds maximum batch limit of 10 calls."
        )

    bible = service.get_audio_bible()
    config = service.get_config()
    preferences = service.get_preferences() if hasattr(service, "get_preferences") else None
    effective_preset = get_preset(preset_id or bible.default_preset)
    effective_set = slugify_name(set_slug or prompt)
    eff_category = classify_sound_category(
        prompt, role=effective_preset.role, set_slug=effective_set
    )
    trace = compile_prompt_with_trace(
        prompt,
        bible,
        preferences=preferences,
        modality="ambience" if effective_preset.role == "ambience" else "sfx",
        category=eff_category,
    )
    compiled_prompt = trace.compiled_prompt

    provider = provider_instance or resolve_sfx_provider(
        config,
        provider_override=provider_override,
        http_client=http_client,
    )
    service.assert_provider_allowed(provider.capabilities)

    quote = provider.estimate(duration_sec=duration_sec, count=total_calls)
    if quote.estimated_max_usd is None:
        raise RuntimeError(
            "Provider cannot determine maximum cost ceiling; generation is held for safety."
        )

    if (
        oversample_factor > 1
        and (provider.capabilities.is_paid_api or quote.estimated_max_usd > 0.0)
        and not allow_paid_oversample
    ):
        raise ValueError(
            f"Best-of-N oversampling ({oversample_factor}x -> {total_calls} calls, "
            f"${quote.estimated_max_usd:.4f}) on a paid/billed provider requires explicit opt-in "
            "(allow_paid_oversample=True)."
        )

    budget: BudgetSummary = service.store.get_budget_summary(
        daily_limit_usd=config.budget.daily_limit_usd,
        session_limit_usd=config.budget.session_limit_usd,
        day_start_iso=utc_day_start_iso(),
    )

    warnings = list(quote.warnings)
    if oversample_factor > 1:
        warnings.append(
            f"Best-of-N 리랭킹 활성: 내부적으로 {total_calls}회 생성 후 "
            f"취향/품질/MMR 다양성 상위 {count}종만 선별합니다."
        )

    payload = {
        "prompt": prompt,
        "compiled_prompt": compiled_prompt,
        "negative_prompt": trace.negative_prompt,
        "sound_category": trace.sound_category,
        "adaptation_trace": trace.model_dump(mode="json"),
        "set_slug": effective_set,
        "display_name": " ".join((display_name or prompt).strip().split())[:80],
        "count": count,
        "oversample_factor": oversample_factor,
        "total_calls": total_calls,
        "duration_sec": duration_sec,
        "preset_id": effective_preset.preset_id,
        "provider_override": provider_override,
        "export_subdir": export_subdir or effective_preset.default_subdir,
    }
    job = service.store.create_quote_job(
        quote_id=quote.quote_id,
        provider_id=quote.provider_id,
        model_id=quote.model_id,
        estimated_usd=quote.estimated_max_usd,
        payload=payload,
    )

    return {
        "quote_id": quote.quote_id,
        "job_id": job.id,
        "provider_id": quote.provider_id,
        "model_id": quote.model_id,
        "license_id": provider.capabilities.license_id,
        "commercial_cleared": provider.capabilities.commercial_cleared,
        "set_slug": effective_set,
        "sound_category": trace.sound_category,
        "candidate_count": count,
        "oversample_factor": oversample_factor,
        "max_calls": quote.max_calls,
        "estimated_max_usd": quote.estimated_max_usd,
        "compiled_prompt": compiled_prompt,
        "negative_prompt": trace.negative_prompt,
        "adaptation_trace": trace.model_dump(mode="json"),
        "preset_id": effective_preset.preset_id,
        "warnings": warnings,
        "budget": budget.model_dump(mode="json"),
        "within_budget": (
            quote.estimated_max_usd <= budget.session_limit_usd
            and quote.estimated_max_usd <= budget.remaining_daily_usd
        ),
    }


def execute_sfx_job(
    service: Any,
    *,
    quote_id: str,
    request_key: str | None = None,
    seed_base: int | None = None,
    provider_instance: BaseAudioProvider | None = None,
    http_client: httpx.Client | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> JobRecord:
    """Atomically reserve budget and execute an approved SFX quote.

    Safety guarantees:
    - Idempotent via `request_key`: identical replay returns existing job; mismatch raises error.
    - Budget is reserved inside an immediate SQLite transaction before any provider call.
    - Partial batch failure: succeeded candidates are ingested & ready to preview immediately;
      any timed-out candidate is isolated as `unknown_billing` with its reserved cost preserved
      (never silently zeroed or auto-retried).
    - Raw provider bytes are stored verbatim as `v1_raw`; if format/peak differs from preset,
      a Unity/preset-ready derived child (`v2_derived`) is created automatically without ever
      auto-trimming leading silence.
    """
    config = service.get_config()
    quote_job = service.store.get_quote(quote_id)
    payload = quote_job.payload

    provider = provider_instance or resolve_sfx_provider(
        config,
        provider_override=payload.get("provider_override"),
        http_client=http_client,
    )
    caps = provider.capabilities
    service.assert_provider_allowed(caps)

    if config.commercial_only and not caps.commercial_cleared:
        raise CommercialPolicyError(f"Provider '{caps.provider_id}' is not commercial-cleared.")

    eff_request_key = request_key or f"exec:{quote_id}"
    exec_payload = {**payload, "quote_id": quote_id}

    job, was_replayed = service.store.reserve_job_atomic(
        request_key=eff_request_key,
        quote_id=quote_id,
        provider_id=caps.provider_id,
        model_id=caps.model_id,
        estimated_usd=quote_job.estimated_usd,
        daily_limit_usd=config.budget.daily_limit_usd,
        session_limit_usd=config.budget.session_limit_usd,
        day_start_iso=utc_day_start_iso(),
        payload=exec_payload,
    )
    if was_replayed:
        return job

    count = int(payload["count"])
    oversample_factor = int(payload.get("oversample_factor") or 1)
    total_calls = int(payload.get("total_calls") or (count * oversample_factor))
    duration_sec = float(payload["duration_sec"])
    compiled_prompt = str(payload["compiled_prompt"])
    negative_prompt = payload.get("negative_prompt")
    sound_category = str(payload.get("sound_category") or "general")
    set_slug = str(payload["set_slug"])
    preset_id = str(payload["preset_id"])
    export_subdir = str(payload.get("export_subdir") or get_preset(preset_id).default_subdir)
    preset = get_preset(preset_id)
    per_candidate_est = round(quote_job.estimated_usd / max(1, total_calls), 6)

    game_prof = service.get_game_profile() if hasattr(service, "get_game_profile") else None
    style_bucket_key = game_prof.style_bucket_key if game_prof is not None else None
    try_worker_clap = (
        oversample_factor > 1
        and worker_supports_clap_embedding(config.worker.worker_url, http_client=http_client)
    )

    candidates: list[CandidateGenerationResult] = []
    ranking_breakdowns: list[dict[str, Any]] = []
    archived_count = 0
    known_cost = 0.0
    unknown_reserved = 0.0
    any_unknown = False
    any_succeeded = False

    def _ingest_selected_artifact(
        *,
        slot_idx: int,
        raw_tmp: Path,
        actual_cost: float,
        precomputed_embeddings: list[Any] | None = None,
    ) -> CandidateGenerationResult:
        asset_slug = f"{set_slug}_{slot_idx:02d}"
        default_rel_path = f"{export_subdir.rstrip('/')}/{asset_slug}.{preset.format}"
        base_display = " ".join(
            str(payload.get("display_name") or payload.get("prompt") or "").strip().split()
        )[:80]
        ver_display = (
            f"{base_display} #{slot_idx}" if (base_display and count > 1) else base_display
        )
        raw_ver, raw_qa = service.ingest_audio(
            raw_tmp,
            set_slug=set_slug,
            asset_slug=asset_slug,
            set_display_name=base_display,
            display_name=ver_display,
            role=preset.role,
            preset_id=preset.preset_id,
            default_rel_path=default_rel_path,
            prompt=compiled_prompt,
            provider_id=caps.provider_id,
            model_id=caps.model_id,
            license_id=caps.license_id,
            commercial_cleared=caps.commercial_cleared,
            terms_url=caps.terms_url,
            terms_checked_at=utc_now_iso(),
            candidate_group_id=job.id,
            sound_category=sound_category,
            warm_preview=False,
        )
        for emb in precomputed_embeddings or []:
            service.store.upsert_audio_embedding(
                version_id=raw_ver.id,
                model_key=emb.model_key,
                dim=emb.dim,
                vector_blob=vector_to_blob(emb.vector),
                text_alignment=emb.text_alignment,
            )

        derived_ver_id: str | None = None
        final_qa = raw_qa
        needs_conversion = (
            raw_ver.channels != preset.channels
            or raw_ver.sample_rate != preset.sample_rate
            or (preset.bit_depth is not None and raw_ver.bit_depth != preset.bit_depth)
            or (raw_qa.peak_dbfs is not None and raw_qa.peak_dbfs > preset.max_peak_dbfs)
        )
        if needs_conversion and raw_qa.verdict != "blocked":
            derived_ver, derived_qa = service.process_audio(
                raw_ver.id,
                ProcessOptions(
                    attenuate_peak_to_preset=True,
                    preset_id=preset.preset_id,
                ),
                display_name=raw_ver.display_name,
                auto_game_spec=True,
            )
            derived_ver_id = derived_ver.id
            final_qa = derived_qa
        elif raw_qa.decode_verified:
            warm_playback_caches((service.paths.agent_dir / raw_ver.rel_path).resolve())

        return CandidateGenerationResult(
            index=slot_idx,
            asset_slug=asset_slug,
            status="succeeded",
            raw_version_id=raw_ver.id,
            derived_version_id=derived_ver_id,
            qa_verdict=final_qa.verdict,
            cost_usd=round(float(actual_cost), 6),
        )

    with tempfile.TemporaryDirectory(prefix="soundforge_gen_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        if oversample_factor <= 1:
            for idx in range(1, count + 1):
                _emit_progress(
                    progress_callback,
                    f"SFX 생성 중 ({idx}/{count})...",
                    idx - 1,
                    count,
                )
                asset_slug = f"{set_slug}_{idx:02d}"
                cand_seed = (seed_base + idx - 1) if seed_base is not None else None
                try:
                    artifact = provider.generate_sfx(
                        prompt=compiled_prompt,
                        duration_sec=duration_sec,
                        seed=cand_seed,
                        negative_prompt=negative_prompt,
                    )
                    known_cost += float(artifact.actual_cost_usd)
                    raw_tmp = tmp_root / f"{asset_slug}{artifact.codec_ext}"
                    raw_tmp.write_bytes(artifact.audio_bytes)
                    _emit_progress(
                        progress_callback,
                        f"게임 규격 변환 및 QA 검사 중 ({idx}/{count})...",
                        idx,
                        count,
                    )
                    candidates.append(
                        _ingest_selected_artifact(
                            slot_idx=idx,
                            raw_tmp=raw_tmp,
                            actual_cost=artifact.actual_cost_usd,
                        )
                    )
                    any_succeeded = True
                except ProviderTimeoutUnknownError as exc:
                    any_unknown = True
                    unknown_reserved += per_candidate_est
                    candidates.append(
                        CandidateGenerationResult(
                            index=idx,
                            asset_slug=asset_slug,
                            status="unknown_billing",
                            cost_usd=None,
                            error=str(exc),
                        )
                    )
                except Exception as exc:
                    candidates.append(
                        CandidateGenerationResult(
                            index=idx,
                            asset_slug=asset_slug,
                            status="failed",
                            cost_usd=0.0,
                            error=str(exc),
                        )
                    )
        else:
            # Best-of-N oversampling -> QA + Dual Embeddings -> MMR top-K selection
            pool: list[RankableCandidate] = []
            errors_or_unknown: list[CandidateGenerationResult] = []
            for call_idx in range(1, total_calls + 1):
                _emit_progress(
                    progress_callback,
                    f"Best-of-N SFX 후보 생성 중 ({call_idx}/{total_calls})...",
                    call_idx - 1,
                    total_calls + 1,
                )
                cand_seed = (seed_base + call_idx - 1) if seed_base is not None else None
                try:
                    artifact = provider.generate_sfx(
                        prompt=compiled_prompt,
                        duration_sec=duration_sec,
                        seed=cand_seed,
                        negative_prompt=negative_prompt,
                    )
                    known_cost += float(artifact.actual_cost_usd)
                    raw_tmp = tmp_root / f"pool_{call_idx:02d}{artifact.codec_ext}"
                    raw_tmp.write_bytes(artifact.audio_bytes)
                    _, pre_qa = inspect_audio_file(
                        raw_tmp,
                        version_id=f"pool@{call_idx}",
                        role=preset.role,
                        preset=preset,
                    )
                    embs = extract_dual_embeddings(
                        raw_tmp,
                        prompt=compiled_prompt,
                        worker_url=config.worker.worker_url,
                        try_worker_clap=try_worker_clap,
                        http_client=http_client,
                    )
                    pool.append(
                        RankableCandidate(
                            index=call_idx,
                            qa=pre_qa,
                            embeddings={e.model_key: e for e in embs},
                            payload={
                                "raw_tmp": raw_tmp,
                                "actual_cost": artifact.actual_cost_usd,
                                "embeddings": embs,
                            },
                        )
                    )
                except ProviderTimeoutUnknownError as exc:
                    any_unknown = True
                    unknown_reserved += per_candidate_est
                    errors_or_unknown.append(
                        CandidateGenerationResult(
                            index=call_idx,
                            asset_slug=f"{set_slug}_pool_{call_idx:02d}",
                            status="unknown_billing",
                            cost_usd=None,
                            error=str(exc),
                        )
                    )
                except Exception as exc:
                    errors_or_unknown.append(
                        CandidateGenerationResult(
                            index=call_idx,
                            asset_slug=f"{set_slug}_pool_{call_idx:02d}",
                            status="failed",
                            cost_usd=0.0,
                            error=str(exc),
                        )
                    )

            _emit_progress(
                progress_callback,
                f"QA·취향 리랭킹으로 상위 {count}종 선별 중...",
                total_calls,
                total_calls + 1,
            )
            selected_pool, breakdowns = rank_candidates_with_mmr(
                pool,
                top_k=count,
                store=service.store,
                modality="ambience" if preset.role == "ambience" else "sfx",
                sound_category=sound_category,
                style_bucket_key=style_bucket_key,
            )
            ranking_breakdowns = [b.model_dump(mode="json") for b in breakdowns]
            archived_count = max(0, len(pool) - len(selected_pool))

            for slot_idx, chosen in enumerate(selected_pool, start=1):
                candidates.append(
                    _ingest_selected_artifact(
                        slot_idx=slot_idx,
                        raw_tmp=chosen.payload["raw_tmp"],
                        actual_cost=chosen.payload["actual_cost"],
                        precomputed_embeddings=chosen.payload["embeddings"],
                    )
                )
                any_succeeded = True
            candidates.extend(errors_or_unknown)

    if any_unknown:
        final_status = "unknown_billing"
        final_reserved = round(unknown_reserved, 6)
    elif any_succeeded:
        final_status = "succeeded"
        final_reserved = 0.0
    else:
        final_status = "failed"
        final_reserved = 0.0

    result_payload = {
        "set_slug": set_slug,
        "preset_id": preset.preset_id,
        "oversample_factor": oversample_factor,
        "archived_candidates_count": archived_count,
        "ranking_breakdowns": ranking_breakdowns,
        "candidates": [c.model_dump(mode="json") for c in candidates],
        "succeeded_count": sum(1 for c in candidates if c.status == "succeeded"),
        "failed_count": sum(1 for c in candidates if c.status == "failed"),
        "unknown_billing_count": sum(1 for c in candidates if c.status == "unknown_billing"),
        "sha256_manifest": sha256_file(service.paths.manifest)
        if service.paths.manifest.is_file()
        else None,
    }
    return service.store.finalize_job(
        job.id,
        status=final_status,
        actual_usd=round(known_cost, 6),
        reserved_usd=final_reserved,
        result=result_payload,
    )


def estimate_bgm_job(
    service: Any,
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
    quality_mode: BgmQualityMode = "ultra",
    oversample_factor: int = 1,
    allow_paid_oversample: bool = False,
    task_type: Literal["text2music", "cover", "repaint"] = "text2music",
    reference_version_id: str | None = None,
    use_pinned_anchor: bool = False,
    source_version_id: str | None = None,
    audio_cover_strength: float = 0.72,
    repainting_start_sec: float | None = None,
    repainting_end_sec: float | None = None,
    provider_instance: BaseAudioProvider | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Dry-run BGM/Ambience quote with commercial guardrails, quality mode & Best-of-N support."""
    if quality_mode not in ("ultra", "high", "fast"):
        raise ValueError("quality_mode must be one of 'ultra', 'high', or 'fast'.")
    if task_type not in ("text2music", "cover", "repaint"):
        raise ValueError("task_type must be one of 'text2music', 'cover', or 'repaint'.")
    if task_type in ("cover", "repaint") and not source_version_id:
        raise ValueError(f"task_type='{task_type}' requires source_version_id.")
    if task_type == "repaint":
        if (
            repainting_start_sec is None
            or repainting_end_sec is None
            or repainting_end_sec <= repainting_start_sec
        ):
            raise ValueError(
                "task_type='repaint' requires repainting_start_sec < repainting_end_sec."
            )
    if oversample_factor < 1 or oversample_factor > 3:
        raise ValueError("oversample_factor must be between 1 and 3.")
    total_calls = count * oversample_factor
    if total_calls > 6:
        raise ValueError(
            f"BGM count ({count}) * oversample_factor ({oversample_factor}) = {total_calls} "
            "exceeds maximum batch limit of 6 calls."
        )

    eff_ref_version_id = reference_version_id
    if (
        eff_ref_version_id is None
        and use_pinned_anchor
        and task_type == "text2music"
        and hasattr(service, "list_reference_anchors")
    ):
        bgm_anchors = service.list_reference_anchors(modality="bgm")
        if bgm_anchors:
            eff_ref_version_id = bgm_anchors[0].version_id

    bible = service.get_audio_bible()
    config = service.get_config()
    preferences = service.get_preferences() if hasattr(service, "get_preferences") else None
    effective_preset = get_preset(preset_id)
    effective_set = slugify_name(set_slug or f"bgm_{prompt}")
    eff_category = classify_sound_category(
        prompt, role=effective_preset.role, set_slug=effective_set
    )
    trace = compile_prompt_with_trace(
        prompt,
        bible,
        preferences=preferences,
        modality="ambience" if effective_preset.role == "ambience" else "bgm",
        category=eff_category,
        instrumental=instrumental,
    )
    compiled_prompt = trace.compiled_prompt

    provider = provider_instance or resolve_bgm_provider(
        config,
        provider_override=provider_override,
        http_client=http_client,
    )
    service.assert_provider_allowed(provider.capabilities)

    quote = provider.estimate(duration_sec=duration_sec, count=total_calls)
    if quote.estimated_max_usd is None:
        raise RuntimeError(
            "Provider cannot determine maximum cost ceiling; generation is held for safety."
        )

    if (
        oversample_factor > 1
        and (provider.capabilities.is_paid_api or quote.estimated_max_usd > 0.0)
        and not allow_paid_oversample
    ):
        raise ValueError(
            f"Best-of-N oversampling ({oversample_factor}x -> {total_calls} calls, "
            f"${quote.estimated_max_usd:.4f}) on a paid/billed provider requires explicit opt-in "
            "(allow_paid_oversample=True)."
        )

    budget: BudgetSummary = service.store.get_budget_summary(
        daily_limit_usd=config.budget.daily_limit_usd,
        session_limit_usd=config.budget.session_limit_usd,
        day_start_iso=utc_day_start_iso(),
    )

    warnings = list(quote.warnings)
    if oversample_factor > 1:
        warnings.append(
            f"Best-of-N BGM 리랭킹 활성: GPU 배치로 {total_calls}곡 생성 후 "
            f"QA·CLAP 프롬프트 일치도·취향·MMR 다양성 상위 {count}곡만 선별합니다."
        )
    if eff_ref_version_id:
        warnings.append(
            f"스타일 레퍼런스 앵커({eff_ref_version_id})의 음색·분위기를 생성에 반영합니다."
        )
    if task_type == "cover" and source_version_id:
        warnings.append(
            f"기존 버전({source_version_id})의 멜로디·구조를 유지하며 {quality_mode.upper()} "
            f"스튜디오 품질로 리마스터합니다 (강도 {audio_cover_strength:.2f})."
        )
    elif task_type == "repaint" and source_version_id:
        warnings.append(
            f"기존 버전({source_version_id})의 {repainting_start_sec:.1f}s~"
            f"{repainting_end_sec:.1f}s 구간만 자연스럽게 재작곡(Repaint)합니다."
        )

    payload = {
        "modality": "bgm",
        "prompt": prompt,
        "compiled_prompt": compiled_prompt,
        "negative_prompt": trace.negative_prompt,
        "sound_category": trace.sound_category,
        "adaptation_trace": trace.model_dump(mode="json"),
        "set_slug": effective_set,
        "display_name": " ".join((display_name or prompt).strip().split())[:80],
        "count": count,
        "oversample_factor": oversample_factor,
        "total_calls": total_calls,
        "duration_sec": duration_sec,
        "bpm": bpm,
        "instrumental": instrumental,
        "loop_crossfade_ms": loop_crossfade_ms,
        "quality_mode": quality_mode,
        "task_type": task_type,
        "reference_version_id": eff_ref_version_id,
        "source_version_id": source_version_id,
        "audio_cover_strength": float(audio_cover_strength),
        "repainting_start_sec": repainting_start_sec,
        "repainting_end_sec": repainting_end_sec,
        "preset_id": effective_preset.preset_id,
        "provider_override": provider_override,
        "export_subdir": export_subdir or effective_preset.default_subdir,
    }
    job = service.store.create_quote_job(
        quote_id=quote.quote_id,
        provider_id=quote.provider_id,
        model_id=quote.model_id,
        estimated_usd=quote.estimated_max_usd,
        payload=payload,
    )

    return {
        "quote_id": quote.quote_id,
        "job_id": job.id,
        "modality": "bgm",
        "provider_id": quote.provider_id,
        "model_id": quote.model_id,
        "license_id": provider.capabilities.license_id,
        "commercial_cleared": provider.capabilities.commercial_cleared,
        "set_slug": effective_set,
        "sound_category": trace.sound_category,
        "candidate_count": count,
        "oversample_factor": oversample_factor,
        "max_calls": quote.max_calls,
        "estimated_max_usd": quote.estimated_max_usd,
        "compiled_prompt": compiled_prompt,
        "negative_prompt": trace.negative_prompt,
        "adaptation_trace": trace.model_dump(mode="json"),
        "bpm": bpm,
        "duration_sec": duration_sec,
        "loop_crossfade_ms": loop_crossfade_ms,
        "quality_mode": quality_mode,
        "task_type": task_type,
        "reference_version_id": eff_ref_version_id,
        "source_version_id": source_version_id,
        "preset_id": effective_preset.preset_id,
        "warnings": warnings,
        "budget": budget.model_dump(mode="json"),
        "within_budget": (
            quote.estimated_max_usd <= budget.session_limit_usd
            and quote.estimated_max_usd <= budget.remaining_daily_usd
        ),
    }


def execute_bgm_job(
    service: Any,
    *,
    quote_id: str,
    request_key: str | None = None,
    seed_base: int | None = None,
    provider_instance: BaseAudioProvider | None = None,
    http_client: httpx.Client | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> JobRecord:
    """Execute an approved BGM quote, preserve raw WAV, and create studio-mastered derived asset."""
    config = service.get_config()
    quote_job = service.store.get_quote(quote_id)
    payload = quote_job.payload

    provider = provider_instance or resolve_bgm_provider(
        config,
        provider_override=payload.get("provider_override"),
        http_client=http_client,
    )
    caps = provider.capabilities
    service.assert_provider_allowed(caps)

    eff_request_key = request_key or f"exec:{quote_id}"
    exec_payload = {**payload, "quote_id": quote_id}

    job, was_replayed = service.store.reserve_job_atomic(
        request_key=eff_request_key,
        quote_id=quote_id,
        provider_id=caps.provider_id,
        model_id=caps.model_id,
        estimated_usd=quote_job.estimated_usd,
        daily_limit_usd=config.budget.daily_limit_usd,
        session_limit_usd=config.budget.session_limit_usd,
        day_start_iso=utc_day_start_iso(),
        payload=exec_payload,
    )
    if was_replayed:
        return job

    count = int(payload["count"])
    oversample_factor = int(payload.get("oversample_factor") or 1)
    total_calls = int(payload.get("total_calls") or (count * oversample_factor))
    duration_sec = float(payload["duration_sec"])
    bpm = payload.get("bpm")
    instrumental = bool(payload.get("instrumental", True))
    loop_crossfade_ms = payload.get("loop_crossfade_ms")
    raw_qmode = str(payload.get("quality_mode") or "ultra")
    quality_mode: BgmQualityMode = (
        raw_qmode if raw_qmode in ("ultra", "high", "fast") else "ultra"  # type: ignore[assignment]
    )
    task_type = str(payload.get("task_type") or "text2music")
    reference_version_id = payload.get("reference_version_id")
    source_version_id = payload.get("source_version_id")
    audio_cover_strength = float(payload.get("audio_cover_strength") or 0.72)
    repainting_start_sec = payload.get("repainting_start_sec")
    repainting_end_sec = payload.get("repainting_end_sec")

    reference_audio_b64 = _load_version_audio_b64(service, reference_version_id)
    src_audio_b64 = _load_version_audio_b64(service, source_version_id)
    if task_type in ("cover", "repaint") and not src_audio_b64:
        service.store.finalize_job(
            job.id,
            status="failed",
            actual_usd=0.0,
            reserved_usd=0.0,
            result={"error": f"Source audio not found for version '{source_version_id}'."},
        )
        raise FileNotFoundError(
            f"Source audio file not found for version '{source_version_id}'."
        )

    compiled_prompt = str(payload["compiled_prompt"])
    negative_prompt = payload.get("negative_prompt")
    sound_category = str(payload.get("sound_category") or "bgm_adventure")
    set_slug = str(payload["set_slug"])
    preset_id = str(payload["preset_id"])
    preset = get_preset(preset_id)
    export_subdir = str(payload.get("export_subdir") or preset.default_subdir)
    per_candidate_est = round(quote_job.estimated_usd / max(1, total_calls), 6)

    game_prof = service.get_game_profile() if hasattr(service, "get_game_profile") else None
    style_bucket_key = game_prof.style_bucket_key if game_prof is not None else None
    try_worker_clap = oversample_factor > 1 and worker_supports_clap_embedding(
        config.worker.worker_url, http_client=http_client
    )

    candidates: list[CandidateGenerationResult] = []
    ranking_breakdowns: list[dict[str, Any]] = []
    archived_count = 0
    known_cost = 0.0
    unknown_reserved = 0.0
    any_unknown = False
    any_succeeded = False

    eff_loop_ms = (
        float(loop_crossfade_ms)
        if loop_crossfade_ms is not None and float(loop_crossfade_ms) > 0
        else None
    )

    def _ingest_and_master_bgm(
        *,
        slot_idx: int,
        raw_tmp: Path,
        actual_cost: float,
        precomputed_embeddings: list[Any] | None = None,
    ) -> CandidateGenerationResult:
        asset_slug = f"{set_slug}_{slot_idx:02d}"
        default_rel_path = f"{export_subdir.rstrip('/')}/{asset_slug}.{preset.format}"
        base_display = " ".join(
            str(payload.get("display_name") or payload.get("prompt") or "").strip().split()
        )[:80]
        ver_display = (
            f"{base_display} #{slot_idx}" if (base_display and count > 1) else base_display
        )
        raw_ver, raw_qa = service.ingest_audio(
            raw_tmp,
            set_slug=set_slug,
            asset_slug=asset_slug,
            set_display_name=base_display,
            display_name=ver_display,
            role=preset.role,
            preset_id=preset.preset_id,
            default_rel_path=default_rel_path,
            prompt=compiled_prompt,
            provider_id=caps.provider_id,
            model_id=caps.model_id,
            license_id=caps.license_id,
            commercial_cleared=caps.commercial_cleared,
            terms_url=caps.terms_url,
            terms_checked_at=utc_now_iso(),
            candidate_group_id=job.id,
            sound_category=sound_category,
            warm_preview=False,
        )
        for emb in precomputed_embeddings or []:
            service.store.upsert_audio_embedding(
                version_id=raw_ver.id,
                model_key=emb.model_key,
                dim=emb.dim,
                vector_blob=vector_to_blob(emb.vector),
                text_alignment=emb.text_alignment,
            )

        # Build zero-clipping studio-mastered derived child:
        # 28Hz sub-sonic HPF -> 90Hz sub-bass M/S mono centering -> zero-phase high-band
        # de-harsher -> gentle bus glue comp -> optional seamless loop -> 2-pass EBU R128
        # loudnorm -> 4x True-Peak limiter (-1 dBTP)
        derived_ver_id: str | None = None
        final_qa = raw_qa
        if raw_qa.verdict != "blocked":
            derived_ver, derived_qa = service.process_audio(
                raw_ver.id,
                ProcessOptions(
                    fade_in_ms=15.0 if eff_loop_ms is None else None,
                    fade_out_ms=40.0 if eff_loop_ms is None else None,
                    highpass_hz=28.0,
                    mono_below_hz=90.0,
                    deharsh_amount=0.22,
                    comp_threshold_db=-18.0,
                    comp_ratio=1.8,
                    comp_attack_ms=22.0,
                    comp_release_ms=180.0,
                    comp_makeup_db=0.0,
                    attenuate_peak_to_preset=True,
                    loop_crossfade_ms=eff_loop_ms,
                    target_lufs=preset.target_lufs,
                    use_loudnorm=True,
                    true_peak_limit_dbtp=preset.max_peak_dbfs,
                    preset_id=preset.preset_id,
                ),
                display_name=raw_ver.display_name,
                auto_game_spec=True,
            )
            derived_ver_id = derived_ver.id
            final_qa = derived_qa

        return CandidateGenerationResult(
            index=slot_idx,
            asset_slug=asset_slug,
            status="succeeded",
            raw_version_id=raw_ver.id,
            derived_version_id=derived_ver_id,
            qa_verdict=final_qa.verdict,
            cost_usd=round(float(actual_cost), 6),
        )

    def _try_batch_generate(
        total_needed: int, *, include_clap: bool
    ) -> list[Any] | None:
        """Attempt true GPU-batched BGM generation when provider supports `/generate/bgm/batch`."""
        batch_fn = getattr(provider, "generate_bgm_batch", None)
        if batch_fn is None or total_needed <= 1:
            return None
        collected: list[Any] = []
        offset = 0
        while offset < total_needed:
            chunk = min(4, total_needed - offset)
            _emit_progress(
                progress_callback,
                f"GPU 배치 BGM 생성 중 ({offset + 1}~{offset + chunk}/{total_needed})...",
                offset,
                total_needed + 1,
            )
            chunk_seed = (seed_base + offset) if seed_base is not None else None
            res = batch_fn(
                prompt=compiled_prompt,
                duration_sec=duration_sec,
                batch_size=chunk,
                bpm=bpm,
                instrumental=instrumental,
                seed_base=chunk_seed,
                negative_prompt=negative_prompt,
                quality_mode=quality_mode,
                task_type=task_type,
                reference_audio_b64=reference_audio_b64,
                src_audio_b64=src_audio_b64,
                audio_cover_strength=audio_cover_strength,
                repainting_start=repainting_start_sec,
                repainting_end=repainting_end_sec,
                include_clap=include_clap,
            )
            if res is None:
                return None if offset == 0 else collected
            collected.extend(res)
            offset += chunk
        return collected

    with tempfile.TemporaryDirectory(prefix="soundforge_bgm_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        if oversample_factor <= 1:
            batched_artifacts: list[Any] | None = None
            if count > 1:
                try:
                    batched_artifacts = _try_batch_generate(count, include_clap=False)
                except ProviderTimeoutUnknownError as exc:
                    any_unknown = True
                    unknown_reserved += per_candidate_est * count
                    for idx in range(1, count + 1):
                        candidates.append(
                            CandidateGenerationResult(
                                index=idx,
                                asset_slug=f"{set_slug}_{idx:02d}",
                                status="unknown_billing",
                                cost_usd=None,
                                error=str(exc),
                            )
                        )
                    batched_artifacts = []
                except Exception:
                    batched_artifacts = None

            if batched_artifacts is not None:
                for idx, artifact in enumerate(batched_artifacts, start=1):
                    known_cost += float(artifact.actual_cost_usd)
                    raw_tmp = tmp_root / f"{set_slug}_{idx:02d}{artifact.codec_ext}"
                    raw_tmp.write_bytes(artifact.audio_bytes)
                    _emit_progress(
                        progress_callback,
                        f"스튜디오 마스터링 및 QA 검사 중 ({idx}/{len(batched_artifacts)})...",
                        idx,
                        len(batched_artifacts),
                    )
                    candidates.append(
                        _ingest_and_master_bgm(
                            slot_idx=idx,
                            raw_tmp=raw_tmp,
                            actual_cost=artifact.actual_cost_usd,
                        )
                    )
                    any_succeeded = True
            else:
                for idx in range(1, count + 1):
                    _emit_progress(
                        progress_callback,
                        f"BGM 생성 중 ({idx}/{count})...",
                        idx - 1,
                        count + 1,
                    )
                    asset_slug = f"{set_slug}_{idx:02d}"
                    cand_seed = (seed_base + idx - 1) if seed_base is not None else None
                    try:
                        artifact = _call_provider_generate_bgm(
                            provider,
                            prompt=compiled_prompt,
                            duration_sec=duration_sec,
                            bpm=bpm,
                            instrumental=instrumental,
                            seed=cand_seed,
                            negative_prompt=negative_prompt,
                            quality_mode=quality_mode,
                            task_type=task_type,
                            reference_audio_b64=reference_audio_b64,
                            src_audio_b64=src_audio_b64,
                            audio_cover_strength=audio_cover_strength,
                            repainting_start=repainting_start_sec,
                            repainting_end=repainting_end_sec,
                        )
                        known_cost += float(artifact.actual_cost_usd)
                        raw_tmp = tmp_root / f"{asset_slug}{artifact.codec_ext}"
                        raw_tmp.write_bytes(artifact.audio_bytes)
                        _emit_progress(
                            progress_callback,
                            f"스튜디오 마스터링 및 QA 검사 중 ({idx}/{count})...",
                            idx,
                            count + 1,
                        )
                        candidates.append(
                            _ingest_and_master_bgm(
                                slot_idx=idx,
                                raw_tmp=raw_tmp,
                                actual_cost=artifact.actual_cost_usd,
                            )
                        )
                        any_succeeded = True
                    except ProviderTimeoutUnknownError as exc:
                        any_unknown = True
                        unknown_reserved += per_candidate_est
                        candidates.append(
                            CandidateGenerationResult(
                                index=idx,
                                asset_slug=asset_slug,
                                status="unknown_billing",
                                cost_usd=None,
                                error=str(exc),
                            )
                        )
                    except Exception as exc:
                        candidates.append(
                            CandidateGenerationResult(
                                index=idx,
                                asset_slug=asset_slug,
                                status="failed",
                                cost_usd=0.0,
                                error=str(exc),
                            )
                        )
        else:
            # Best-of-N oversampling -> GPU batch + inline CLAP -> Dual Embeddings -> MMR top-K
            pool: list[RankableCandidate] = []
            errors_or_unknown: list[CandidateGenerationResult] = []
            batched_pool: list[Any] | None = None
            try:
                batched_pool = _try_batch_generate(total_calls, include_clap=try_worker_clap)
            except ProviderTimeoutUnknownError as exc:
                any_unknown = True
                unknown_reserved += per_candidate_est * total_calls
                errors_or_unknown.append(
                    CandidateGenerationResult(
                        index=1,
                        asset_slug=f"{set_slug}_pool_01",
                        status="unknown_billing",
                        cost_usd=None,
                        error=str(exc),
                    )
                )
                batched_pool = []
            except Exception:
                batched_pool = None

            if batched_pool is not None:
                for call_idx, artifact in enumerate(batched_pool, start=1):
                    try:
                        known_cost += float(artifact.actual_cost_usd)
                        raw_tmp = tmp_root / f"bgm_pool_{call_idx:02d}{artifact.codec_ext}"
                        raw_tmp.write_bytes(artifact.audio_bytes)
                        _, pre_qa = inspect_audio_file(
                            raw_tmp,
                            version_id=f"bgm_pool@{call_idx}",
                            role=preset.role,
                            preset=preset,
                        )
                        inline_clap = _decode_inline_clap_embedding(
                            (artifact.metadata or {}).get("clap_embedding")
                        )
                        if inline_clap is not None:
                            embs: list[EmbeddingResult] = []
                            try:
                                embs.append(extract_acoustic_32d_from_file(raw_tmp))
                            except Exception:
                                pass
                            embs.append(inline_clap)
                        else:
                            embs = extract_dual_embeddings(
                                raw_tmp,
                                prompt=compiled_prompt,
                                worker_url=config.worker.worker_url,
                                try_worker_clap=try_worker_clap,
                                http_client=http_client,
                            )
                        pool.append(
                            RankableCandidate(
                                index=call_idx,
                                qa=pre_qa,
                                embeddings={e.model_key: e for e in embs},
                                payload={
                                    "raw_tmp": raw_tmp,
                                    "actual_cost": artifact.actual_cost_usd,
                                    "embeddings": embs,
                                },
                            )
                        )
                    except Exception as exc:
                        errors_or_unknown.append(
                            CandidateGenerationResult(
                                index=call_idx,
                                asset_slug=f"{set_slug}_pool_{call_idx:02d}",
                                status="failed",
                                cost_usd=0.0,
                                error=str(exc),
                            )
                        )
            else:
                for call_idx in range(1, total_calls + 1):
                    _emit_progress(
                        progress_callback,
                        f"Best-of-N BGM 후보 생성 중 ({call_idx}/{total_calls})...",
                        call_idx - 1,
                        total_calls + 2,
                    )
                    cand_seed = (seed_base + call_idx - 1) if seed_base is not None else None
                    try:
                        artifact = _call_provider_generate_bgm(
                            provider,
                            prompt=compiled_prompt,
                            duration_sec=duration_sec,
                            bpm=bpm,
                            instrumental=instrumental,
                            seed=cand_seed,
                            negative_prompt=negative_prompt,
                            quality_mode=quality_mode,
                            task_type=task_type,
                            reference_audio_b64=reference_audio_b64,
                            src_audio_b64=src_audio_b64,
                            audio_cover_strength=audio_cover_strength,
                            repainting_start=repainting_start_sec,
                            repainting_end=repainting_end_sec,
                        )
                        known_cost += float(artifact.actual_cost_usd)
                        raw_tmp = tmp_root / f"bgm_pool_{call_idx:02d}{artifact.codec_ext}"
                        raw_tmp.write_bytes(artifact.audio_bytes)
                        _, pre_qa = inspect_audio_file(
                            raw_tmp,
                            version_id=f"bgm_pool@{call_idx}",
                            role=preset.role,
                            preset=preset,
                        )
                        embs = extract_dual_embeddings(
                            raw_tmp,
                            prompt=compiled_prompt,
                            worker_url=config.worker.worker_url,
                            try_worker_clap=try_worker_clap,
                            http_client=http_client,
                        )
                        pool.append(
                            RankableCandidate(
                                index=call_idx,
                                qa=pre_qa,
                                embeddings={e.model_key: e for e in embs},
                                payload={
                                    "raw_tmp": raw_tmp,
                                    "actual_cost": artifact.actual_cost_usd,
                                    "embeddings": embs,
                                },
                            )
                        )
                    except ProviderTimeoutUnknownError as exc:
                        any_unknown = True
                        unknown_reserved += per_candidate_est
                        errors_or_unknown.append(
                            CandidateGenerationResult(
                                index=call_idx,
                                asset_slug=f"{set_slug}_pool_{call_idx:02d}",
                                status="unknown_billing",
                                cost_usd=None,
                                error=str(exc),
                            )
                        )
                    except Exception as exc:
                        errors_or_unknown.append(
                            CandidateGenerationResult(
                                index=call_idx,
                                asset_slug=f"{set_slug}_pool_{call_idx:02d}",
                                status="failed",
                                cost_usd=0.0,
                                error=str(exc),
                            )
                        )

            _emit_progress(
                progress_callback,
                f"QA·CLAP 프롬프트 일치도·취향 리랭킹으로 상위 {count}곡 선별 중...",
                total_calls,
                total_calls + 2,
            )
            selected_pool, breakdowns = rank_candidates_with_mmr(
                pool,
                top_k=count,
                store=service.store,
                modality="ambience" if preset.role == "ambience" else "bgm",
                sound_category=sound_category,
                style_bucket_key=style_bucket_key,
            )
            ranking_breakdowns = [b.model_dump(mode="json") for b in breakdowns]
            archived_count = max(0, len(pool) - len(selected_pool))

            for slot_idx, chosen in enumerate(selected_pool, start=1):
                _emit_progress(
                    progress_callback,
                    f"선별곡 스튜디오 마스터링 중 ({slot_idx}/{len(selected_pool)})...",
                    total_calls + 1,
                    total_calls + 2,
                )
                candidates.append(
                    _ingest_and_master_bgm(
                        slot_idx=slot_idx,
                        raw_tmp=chosen.payload["raw_tmp"],
                        actual_cost=chosen.payload["actual_cost"],
                        precomputed_embeddings=chosen.payload["embeddings"],
                    )
                )
                any_succeeded = True
            candidates.extend(errors_or_unknown)

    if any_unknown:
        final_status = "unknown_billing"
        final_reserved = round(unknown_reserved, 6)
    elif any_succeeded:
        final_status = "succeeded"
        final_reserved = 0.0
    else:
        final_status = "failed"
        final_reserved = 0.0

    result_payload = {
        "modality": "bgm",
        "set_slug": set_slug,
        "preset_id": preset.preset_id,
        "quality_mode": quality_mode,
        "task_type": task_type,
        "reference_version_id": reference_version_id,
        "source_version_id": source_version_id,
        "oversample_factor": oversample_factor,
        "archived_candidates_count": archived_count,
        "ranking_breakdowns": ranking_breakdowns,
        "candidates": [c.model_dump(mode="json") for c in candidates],
        "succeeded_count": sum(1 for c in candidates if c.status == "succeeded"),
        "failed_count": sum(1 for c in candidates if c.status == "failed"),
        "unknown_billing_count": sum(1 for c in candidates if c.status == "unknown_billing"),
        "sha256_manifest": sha256_file(service.paths.manifest)
        if service.paths.manifest.is_file()
        else None,
    }
    return service.store.finalize_job(
        job.id,
        status=final_status,
        actual_usd=round(known_cost, 6),
        reserved_usd=final_reserved,
        result=result_payload,
    )
