"""Closed-loop feedback taxonomy, pairwise preference capture, DSP habit mining, and profile."""

from __future__ import annotations

import statistics
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from soundforge.core.embeddings import blob_to_vector, vector_to_b64
from soundforge.core.models import (
    AudioBible,
    EditHabitEventRecord,
    EngineStat,
    LearnedRule,
    PreferencePairRecord,
    PreferenceProfile,
    ProjectConfig,
    QAReport,
    VersionRecord,
    utc_now_iso,
)
from soundforge.core.storage import StateStore
from soundforge.core.sync import (
    anonymize_project_hash,
    build_anonymous_edit_habit_event,
    build_anonymous_pair_event,
    build_anonymous_review_signal,
    get_or_create_install_hash,
    load_cached_global_priors,
    scrub_prompt_for_hub,
)

Modality = Literal["sfx", "bgm", "ambience"]

MIN_TAG_EVIDENCE = 2
MIN_HABIT_EVIDENCE = 3
GLOBAL_PRIOR_MIN_CONFIDENCE = 0.65


@dataclass(frozen=True)
class FeedbackTagSpec:
    """Declarative specification of a 1-click structured texture/quality feedback tag."""

    tag_id: str
    polarity: Literal["positive", "negative"]
    group: Literal["texture", "space", "attack", "quality", "fit"]
    label_ko: str
    label_en: str
    positive_cue: str | None = None
    negative_cue: str | None = None
    recipe_delta: dict[str, Any] = field(default_factory=dict)
    engine_hint: str | None = None


FEEDBACK_TAGS: dict[str, FeedbackTagSpec] = {
    "too_synthetic": FeedbackTagSpec(
        tag_id="too_synthetic",
        polarity="negative",
        group="texture",
        label_ko="텍스처 인위적/신스",
        label_en="Too synthetic / artificial",
        positive_cue="organic natural foley recording",
        negative_cue="synthetic, electronic, artificial",
        engine_hint="stable_audio_open_small",
    ),
    "too_thin": FeedbackTagSpec(
        tag_id="too_thin",
        polarity="negative",
        group="texture",
        label_ko="가볍고 얇음",
        label_en="Thin / weak body",
        positive_cue="weighty full-bodied low-mid punch",
        negative_cue="thin, tinny, hollow",
        recipe_delta={"thump_gain_mult": 1.18, "highpass_hz": 24.0},
    ),
    "too_harsh": FeedbackTagSpec(
        tag_id="too_harsh",
        polarity="negative",
        group="texture",
        label_ko="고역 날카로움",
        label_en="Harsh / piercing highs",
        positive_cue="warm smooth highs, controlled transient",
        negative_cue="piercing, shrill, harsh metallic",
        recipe_delta={"lowpass_hz": 6500.0},
    ),
    "muddy_boomy": FeedbackTagSpec(
        tag_id="muddy_boomy",
        polarity="negative",
        group="texture",
        label_ko="먹먹함/저역 뭉침",
        label_en="Muddy / boomy low-end",
        positive_cue="crisp clear definition, tight low-end",
        negative_cue="muddy, boomy, muffled",
        recipe_delta={"highpass_hz": 90.0},
    ),
    "tail_too_long": FeedbackTagSpec(
        tag_id="tail_too_long",
        polarity="negative",
        group="space",
        label_ko="잔향/꼬리가 김",
        label_en="Tail / reverb too long",
        positive_cue="short tight dry tail, minimal reverb",
        negative_cue="long reverb tail, cavernous",
        recipe_delta={"room_mix_mult": 0.65, "decay_mult": 1.25},
    ),
    "too_dry": FeedbackTagSpec(
        tag_id="too_dry",
        polarity="negative",
        group="space",
        label_ko="너무 건조함",
        label_en="Too dry / lifeless",
        positive_cue="natural room ambience, subtle tail",
        negative_cue="completely dry, dead",
        recipe_delta={"room_mix_add": 0.08, "room_size_add": 0.12},
    ),
    "slow_attack": FeedbackTagSpec(
        tag_id="slow_attack",
        polarity="negative",
        group="attack",
        label_ko="어택/반응 느림",
        label_en="Slow attack / delayed onset",
        positive_cue="instant crisp transient attack, immediate onset",
        negative_cue="slow fade-in, delayed onset",
        recipe_delta={"force_immediate_onset": True},
    ),
    "artifact_noisy": FeedbackTagSpec(
        tag_id="artifact_noisy",
        polarity="negative",
        group="quality",
        label_ko="노이즈/AI 깨짐",
        label_en="Noisy / AI artifacts",
        positive_cue="clean studio recording, noise-free",
        negative_cue="noisy, distorted, grainy artifact",
    ),
    "off_genre": FeedbackTagSpec(
        tag_id="off_genre",
        polarity="negative",
        group="fit",
        label_ko="게임 분위기 불일치",
        label_en="Does not fit game mood",
        positive_cue="strictly consistent with project genre and tone",
    ),
    "great_texture": FeedbackTagSpec(
        tag_id="great_texture",
        polarity="positive",
        group="texture",
        label_ko="질감/재질 딱 맞음",
        label_en="Great texture & material",
    ),
    "great_punch": FeedbackTagSpec(
        tag_id="great_punch",
        polarity="positive",
        group="attack",
        label_ko="타격감/어택 좋음",
        label_en="Great punch & transient",
    ),
    "great_vibe": FeedbackTagSpec(
        tag_id="great_vibe",
        polarity="positive",
        group="fit",
        label_ko="게임 톤 완벽 일치",
        label_en="Perfect game vibe",
    ),
    "melody_monotonous": FeedbackTagSpec(
        tag_id="melody_monotonous",
        polarity="negative",
        group="quality",
        label_ko="멜로디 단조로움",
        label_en="Monotonous / repetitive melody",
        positive_cue="memorable expressive lead melody, rich harmonic progression",
        negative_cue="repetitive, monotonous, static loop",
    ),
    "arrangement_cluttered": FeedbackTagSpec(
        tag_id="arrangement_cluttered",
        polarity="negative",
        group="texture",
        label_ko="편곡 과밀/복잡",
        label_en="Cluttered / overcrowded arrangement",
        positive_cue="clean transparent arrangement, spacious instrument separation",
        negative_cue="overcrowded, chaotic, cluttered mix",
    ),
    "rhythm_unstable": FeedbackTagSpec(
        tag_id="rhythm_unstable",
        polarity="negative",
        group="attack",
        label_ko="박자/리듬 불안정",
        label_en="Unstable rhythm / tempo drift",
        positive_cue="tight steady rhythmic groove, rock-solid tempo",
        negative_cue="off-beat, erratic tempo drift, sloppy timing",
    ),
    "unwanted_vocals": FeedbackTagSpec(
        tag_id="unwanted_vocals",
        polarity="negative",
        group="quality",
        label_ko="보컬/음성 혼입",
        label_en="Unwanted vocals or speech",
        positive_cue="pure instrumental performance, zero vocals",
        negative_cue="vocals, singing, human voice, spoken words, choral lyrics",
    ),
}


def list_feedback_tags() -> list[dict[str, Any]]:
    """Return structured tag catalog for Web Studio 1-click feedback chips and MCP docs."""
    return [
        {
            "tag_id": spec.tag_id,
            "polarity": spec.polarity,
            "group": spec.group,
            "label_ko": spec.label_ko,
            "label_en": spec.label_en,
            "positive_cue": spec.positive_cue,
            "negative_cue": spec.negative_cue,
        }
        for spec in FEEDBACK_TAGS.values()
    ]


def validate_feedback_tags(tags: list[str] | None) -> list[str]:
    """Validate and deduplicate feedback tag IDs."""
    if not tags:
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        tid = raw.strip().lower()
        if not tid:
            continue
        if tid not in FEEDBACK_TAGS:
            avail = ", ".join(sorted(FEEDBACK_TAGS))
            raise ValueError(f"Unknown feedback tag '{raw}'. Available tags: {avail}")
        if tid not in seen:
            seen.add(tid)
            cleaned.append(tid)
    return cleaned


def modality_from_role(role: str | None) -> Modality:
    low = (role or "").strip().lower()
    if low == "bgm":
        return "bgm"
    if low == "ambience":
        return "ambience"
    return "sfx"


def classify_sound_category(
    prompt: str | None,
    *,
    role: str | None = None,
    set_slug: str | None = None,
) -> str:
    """Classify an SFX/BGM prompt into a clean sound category for scoped preference learning."""
    mod = modality_from_role(role)
    text = f"{prompt or ''} {set_slug or ''}".lower()

    if mod == "ambience":
        return "ambience"
    if mod == "bgm":
        if any(
            k in text
            for k in ("asian", "oriental", "eastern", "guqin", "shamisen", "wuxia", "동양", "무협")
        ):
            return "bgm_eastern"
        if any(
            k in text
            for k in ("boss", "battle", "combat", "war", "dark", "dungeon", "보스", "전투")
        ):
            return "bgm_boss"
        if any(
            k in text for k in ("retro", "pixel", "8-bit", "chiptune", "arcade", "레트로", "픽셀")
        ):
            return "bgm_retro"
        if any(k in text for k in ("mystery", "horror", "ghost", "music box", "신비", "공포")):
            return "bgm_mystery"
        if any(k in text for k in ("sci-fi", "scifi", "cyber", "space", "synth", "우주", "사이버")):
            return "bgm_scifi"
        if any(
            k in text
            for k in ("town", "village", "cozy", "forest", "calm", "tavern", "마을", "평화")
        ):
            return "bgm_town"
        return "bgm_adventure"

    # SFX categories
    if any(
        k in text
        for k in (
            "sword",
            "blade",
            "metal",
            "clash",
            "parry",
            "iron",
            "shield",
            "검",
            "칼",
            "금속",
            "패링",
        )
    ):
        return "combat_metal"
    if any(
        k in text
        for k in (
            "boom",
            "explosion",
            "blast",
            "cannon",
            "impact",
            "smash",
            "hit",
            "폭발",
            "타격",
            "충격",
        )
    ):
        return "impact_explosion"
    if any(
        k in text
        for k in (
            "magic",
            "spell",
            "laser",
            "zap",
            "portal",
            "heal",
            "마법",
            "레이저",
            "스킬",
            "회복",
        )
    ):
        return "magic_spell"
    if any(k in text for k in ("footstep", "step", "walk", "run", "발소리", "발걸음")):
        return "footstep"
    if any(k in text for k in ("paper", "page", "book", "scroll", "map", "종이", "책")):
        return "paper_foley"
    if any(
        k in text
        for k in (
            "ui",
            "click",
            "button",
            "menu",
            "confirm",
            "coin",
            "pickup",
            "버튼",
            "클릭",
            "코인",
        )
    ):
        return "ui_click"
    if any(k in text for k in ("whoosh", "swipe", "swing", "dash", "wind", "rain", "바람", "비")):
        return "whoosh_motion"
    return "sfx_general"


def compute_qa_diff(
    winner_qa: QAReport | None,
    loser_qa: QAReport | None,
    winner_dur_ms: int,
    loser_dur_ms: int,
) -> dict[str, float]:
    """Compute quantitative acoustic delta (winner - loser) between two sibling versions."""
    diff: dict[str, float] = {
        "duration_ms_diff": round(float(winner_dur_ms - loser_dur_ms), 2),
    }
    if winner_qa is None or loser_qa is None:
        return diff

    for field_name in ("crest_factor_db", "lufs_i", "leading_silence_ms", "peak_dbfs"):
        w_val = getattr(winner_qa, field_name)
        l_val = getattr(loser_qa, field_name)
        if w_val is not None and l_val is not None:
            diff[f"{field_name}_diff"] = round(float(w_val - l_val), 3)

    for band, w_db in winner_qa.band_energy_db.items():
        if band in loser_qa.band_energy_db:
            diff[f"band_{band}_diff"] = round(float(w_db - loser_qa.band_energy_db[band]), 3)
    return diff


def extract_edit_habit(
    store: StateStore,
    approved_version: VersionRecord,
    modality: Modality,
) -> EditHabitEventRecord | None:
    """Extract meaningful user DSP edit deltas between root raw version and approved child.

    Ignores automatic preset-only conversion steps (where only `attenuate_peak_to_preset` ran).
    """
    if approved_version.kind != "derived" or not approved_version.parent_version_id:
        return None

    ancestors = store.get_version_ancestors(approved_version.id)
    if not ancestors:
        return None
    raw_root = ancestors[-1]
    chain = [*reversed(ancestors[:-1]), approved_version]

    applied_hp: float | None = None
    applied_lp: float | None = None
    applied_room: float | None = None
    trimmed_leading: float | None = None
    explicit_trim = False

    for ver in chain:
        ep = ver.edit_params or {}
        if ep.get("highpass_hz") is not None:
            applied_hp = float(ep["highpass_hz"])
        if ep.get("lowpass_hz") is not None:
            applied_lp = float(ep["lowpass_hz"])
        if ep.get("room_mix") is not None and float(ep["room_mix"]) > 0.0:
            applied_room = float(ep["room_mix"])
        if ep.get("start_ms") is not None and float(ep["start_ms"]) > 0.0:
            trimmed_leading = (trimmed_leading or 0.0) + float(ep["start_ms"])
            explicit_trim = True
        if ep.get("end_ms") is not None:
            explicit_trim = True

    dur_ratio: float | None = None
    if raw_root.duration_ms > 0 and approved_version.duration_ms > 0:
        ratio = approved_version.duration_ms / float(raw_root.duration_ms)
        if explicit_trim or abs(1.0 - ratio) >= 0.08:
            dur_ratio = round(ratio, 4)

    has_user_edit = any(
        x is not None for x in (dur_ratio, applied_hp, applied_lp, applied_room, trimmed_leading)
    )
    if not has_user_edit:
        return None

    return EditHabitEventRecord(
        id=f"hab_{uuid.uuid4().hex[:12]}",
        approved_version_id=approved_version.id,
        raw_version_id=raw_root.id,
        modality=modality,
        sound_category=approved_version.sound_category or "general",
        duration_ratio=dur_ratio,
        applied_highpass_hz=applied_hp,
        applied_lowpass_hz=applied_lp,
        applied_room_mix=applied_room,
        trimmed_leading_ms=trimmed_leading,
        created_at=utc_now_iso(),
    )


def record_review_learning_signals(
    store: StateStore,
    *,
    project_root: Path,
    bible: AudioBible,
    config: ProjectConfig,
    version: VersionRecord,
    qa: QAReport | None,
    approve: bool,
    tags: list[str],
    existing_profile: PreferenceProfile,
    style_bucket_key: str = "",
    home_dir: Path | None = None,
) -> tuple[PreferenceProfile, dict[str, Any]]:
    """Capture pairwise preferences, co-winner invalidations, DSP habits, and Hub outbox events."""
    from soundforge.core.ranker import train_and_store_preference_models

    asset = store.get_asset(version.asset_id)
    modality = modality_from_role(asset.role)
    category = version.sound_category or classify_sound_category(
        version.prompt, role=asset.role, set_slug=asset.slug
    )

    install_hash = get_or_create_install_hash(home_dir)
    project_hash = anonymize_project_hash(project_root, home_dir)
    prompt_tokens = scrub_prompt_for_hub(
        version.prompt,
        project_name=bible.project_name,
        forbidden_terms=bible.forbidden_elements,
    )
    share_enabled = config.hub.enabled and config.hub.share_anonymous_signals

    def _pair_embedding_fields(
        win_ver_id: str, lose_ver_id: str
    ) -> tuple[str | None, int | None, str | None, str | None]:
        for mk in ("clap_htsat_512d", "acoustic_32d_v1"):
            we = store.get_audio_embedding(win_ver_id, mk)
            le = store.get_audio_embedding(lose_ver_id, mk)
            if we is not None and le is not None and we[0].dim == le[0].dim:
                return (
                    mk,
                    we[0].dim,
                    vector_to_b64(blob_to_vector(we[1], we[0].dim)),
                    vector_to_b64(blob_to_vector(le[1], le[0].dim)),
                )
        return None, None, None, None

    created_pair_ids: list[str] = []
    invalidated_pair_ids: list[str] = []
    recorded_habit_id: str | None = None

    group_id = version.candidate_group_id
    siblings = store.get_latest_version_per_asset_in_group(group_id) if group_id else {}

    if approve:
        # 1. Co-Winner Protection: invalidate any prior implicit_sibling pairs where this asset lost
        if group_id:
            invalidated_pair_ids = store.invalidate_implicit_pairs_for_winner(
                group_id, version.asset_id
            )
            if share_enabled:
                for inv_id in invalidated_pair_ids:
                    store.enqueue_sync_event(
                        "pair_invalidation",
                        {
                            "pair_id": inv_id,
                            "install_hash": install_hash,
                            "project_hash": project_hash,
                            "reason": "co_winner_approved",
                            "invalidated_at": utc_now_iso(),
                        },
                    )

            # 2. Pair winner against unreviewed (implicit_sibling) or rejected (explicit_reject)
            for sib_asset_id, (sib_ver, _sib_asset) in siblings.items():
                if sib_asset_id == version.asset_id:
                    continue
                if sib_ver.review_status == "approved":
                    continue  # Co-winner: never treat as loser!

                is_explicit = sib_ver.review_status == "rejected"
                source: Literal["explicit_reject", "implicit_sibling"] = (
                    "explicit_reject" if is_explicit else "implicit_sibling"
                )
                weight = 1.0 if is_explicit else 0.4
                sib_qa = store.get_latest_qa_report(sib_ver.id)
                sib_tags = (
                    store.get_latest_review_tags_for_version(sib_ver.id) if is_explicit else []
                )
                pair = PreferencePairRecord(
                    id=f"pair_{uuid.uuid4().hex[:12]}",
                    candidate_group_id=group_id,
                    sound_category=category,
                    modality=modality,
                    winner_version_id=version.id,
                    loser_version_id=sib_ver.id,
                    winner_asset_id=version.asset_id,
                    loser_asset_id=sib_asset_id,
                    source=source,
                    weight=weight,
                    winner_tags=list(tags),
                    loser_tags=sib_tags,
                    qa_diff=compute_qa_diff(qa, sib_qa, version.duration_ms, sib_ver.duration_ms),
                    created_at=utc_now_iso(),
                )
                stored_pair = store.upsert_preference_pair(pair)
                created_pair_ids.append(stored_pair.id)

                if share_enabled:
                    emb_mk, emb_dim, w_b64, l_b64 = _pair_embedding_fields(version.id, sib_ver.id)
                    store.enqueue_sync_event(
                        "preference_pair",
                        build_anonymous_pair_event(
                            stored_pair,
                            project_hash=project_hash,
                            install_hash=install_hash,
                            genre=bible.genre,
                            winner_provider=version.provider_id,
                            winner_model=version.model_id,
                            loser_provider=sib_ver.provider_id,
                            loser_model=sib_ver.model_id,
                            prompt_tokens=prompt_tokens,
                            style_bucket_key=style_bucket_key,
                            embedding_model=emb_mk,
                            embedding_dim=emb_dim,
                            winner_embedding_b64=w_b64,
                            loser_embedding_b64=l_b64,
                        ),
                    )

        # 3. Extract DSP editing habits if user trimmed/filtered/reverbed before approving
        habit = extract_edit_habit(store, version, modality)
        if habit is not None:
            store.insert_edit_habit(habit)
            recorded_habit_id = habit.id
            if share_enabled:
                store.enqueue_sync_event(
                    "edit_habit",
                    build_anonymous_edit_habit_event(
                        habit,
                        project_hash=project_hash,
                        install_hash=install_hash,
                        genre=bible.genre,
                        provider_id=version.provider_id,
                    ),
                )
    else:
        # Rejected: upgrade/insert explicit_reject pair against any approved sibling in same group
        if group_id:
            for sib_asset_id, (sib_ver, _sib_asset) in siblings.items():
                if sib_asset_id == version.asset_id or sib_ver.review_status != "approved":
                    continue
                sib_qa = store.get_latest_qa_report(sib_ver.id)
                sib_tags = store.get_latest_review_tags_for_version(sib_ver.id)
                pair = PreferencePairRecord(
                    id=f"pair_{uuid.uuid4().hex[:12]}",
                    candidate_group_id=group_id,
                    sound_category=category,
                    modality=modality,
                    winner_version_id=sib_ver.id,
                    loser_version_id=version.id,
                    winner_asset_id=sib_asset_id,
                    loser_asset_id=version.asset_id,
                    source="explicit_reject",
                    weight=1.0,
                    winner_tags=sib_tags,
                    loser_tags=list(tags),
                    qa_diff=compute_qa_diff(sib_qa, qa, sib_ver.duration_ms, version.duration_ms),
                    created_at=utc_now_iso(),
                )
                stored_pair = store.upsert_preference_pair(pair)
                created_pair_ids.append(stored_pair.id)
                if share_enabled:
                    emb_mk, emb_dim, w_b64, l_b64 = _pair_embedding_fields(sib_ver.id, version.id)
                    store.enqueue_sync_event(
                        "preference_pair",
                        build_anonymous_pair_event(
                            stored_pair,
                            project_hash=project_hash,
                            install_hash=install_hash,
                            genre=bible.genre,
                            winner_provider=sib_ver.provider_id,
                            winner_model=sib_ver.model_id,
                            loser_provider=version.provider_id,
                            loser_model=version.model_id,
                            prompt_tokens=prompt_tokens,
                            style_bucket_key=style_bucket_key,
                            embedding_model=emb_mk,
                            embedding_dim=emb_dim,
                            winner_embedding_b64=w_b64,
                            loser_embedding_b64=l_b64,
                        ),
                    )

    # Always enqueue a lightweight anonymized review signal (captures count=1 tagged reviews too)
    if share_enabled:
        store.enqueue_sync_event(
            "review_signal",
            build_anonymous_review_signal(
                review_status="approved" if approve else "rejected",
                tags=tags,
                modality=modality,
                sound_category=category,
                genre=bible.genre,
                provider_id=version.provider_id,
                model_id=version.model_id,
                prompt_tokens=prompt_tokens,
                project_hash=project_hash,
                install_hash=install_hash,
                style_bucket_key=style_bucket_key,
            ),
        )

    # Retrain lightweight Bradley-Terry pairwise preference model when embeddings exist
    trained_models = train_and_store_preference_models(
        store, modality=modality, sound_category=category
    )

    global_priors = load_cached_global_priors(home_dir)
    updated_profile = rebuild_preference_profile(
        store,
        existing_profile,
        global_priors=global_priors,
        genre_hint=bible.genre,
    )
    summary = {
        "created_pair_ids": created_pair_ids,
        "invalidated_pair_ids": invalidated_pair_ids,
        "recorded_habit_id": recorded_habit_id,
        "trained_models": [m.model_dump(mode="json") for m in trained_models],
        "active_rule_count": sum(1 for r in updated_profile.learned_rules if r.enabled),
        "pending_sync_count": store.count_pending_sync_events(),
    }
    return updated_profile, summary


def rebuild_preference_profile(
    store: StateStore,
    existing_profile: PreferenceProfile,
    *,
    global_priors: dict[str, Any] | None = None,
    genre_hint: str = "",
) -> PreferenceProfile:
    """Aggregate SQLite reviews, pairwise comparisons, DSP habits, and cached global priors."""
    reviews = store.list_review_events_enriched(limit=500)
    active_pairs = store.list_preference_pairs(active_only=True, limit=500)
    edit_habits = store.list_edit_habits(limit=500)

    disabled_set = set(existing_profile.disabled_rule_ids)
    pinned_set = set(existing_profile.pinned_rule_ids)
    existing_by_id = {r.rule_id: r for r in existing_profile.learned_rules}

    tag_counts: dict[str, int] = {}
    # (modality, tag_id) -> {"count": int, "decayed": float}
    mod_tag_stats: dict[tuple[Modality, str], dict[str, float]] = {}
    # modality -> provider_id -> {"approved": int, "rejected": int, "implicit_losses": int}
    eng_raw: dict[str, dict[str, dict[str, int]]] = {}
    # modality -> list of approved crest_factor_db
    approved_crests: dict[str, list[float]] = {}
    # instrument -> {"pos": float, "neg": float}
    inst_counts: dict[str, dict[str, float]] = {}

    for idx, rev in enumerate(reviews):
        recency_w = 1.0 if idx < 30 else (0.5 ** ((idx - 30) / 30.0))
        mod = modality_from_role(rev["asset_role"])
        prov = str(rev["provider_id"] or "unknown")
        status = rev["status"]

        eng_raw.setdefault(mod, {}).setdefault(
            prov, {"approved": 0, "rejected": 0, "implicit_losses": 0}
        )
        if status == "approved":
            eng_raw[mod][prov]["approved"] += 1
            if rev["qa_crest_factor_db"] is not None:
                approved_crests.setdefault(mod, []).append(float(rev["qa_crest_factor_db"]))
        else:
            eng_raw[mod][prov]["rejected"] += 1

        # Mine instrument credits from composed BGM versions
        ep = rev.get("edit_params") or {}
        for credit in ep.get("instrument_credits") or []:
            inst_name = str(credit.get("instrument") or "").strip().lower()
            if not inst_name:
                continue
            bucket = inst_counts.setdefault(inst_name, {"pos": 0.0, "neg": 0.0})
            if status == "approved":
                bucket["pos"] += recency_w
            else:
                bucket["neg"] += recency_w

        for tid in rev.get("tags") or []:
            if tid not in FEEDBACK_TAGS:
                continue
            tag_counts[tid] = tag_counts.get(tid, 0) + 1
            key = (mod, tid)
            st = mod_tag_stats.setdefault(key, {"count": 0.0, "decayed": 0.0})
            st["count"] += 1.0
            st["decayed"] += recency_w

    # Account for implicit sibling losses in engine win rates
    for pair in active_pairs:
        if pair.source != "implicit_sibling":
            continue
        try:
            loser_ver = store.get_version(pair.loser_version_id)
        except KeyError:
            continue
        eng_raw.setdefault(pair.modality, {}).setdefault(
            loser_ver.provider_id, {"approved": 0, "rejected": 0, "implicit_losses": 0}
        )
        eng_raw[pair.modality][loser_ver.provider_id]["implicit_losses"] += 1

    now = utc_now_iso()
    rules: list[LearnedRule] = []
    seen_rule_ids: set[str] = set()

    def _add_rule(
        *,
        rule_id: str,
        scope: Literal["global", "sfx", "bgm", "category"],
        kind: Literal[
            "positive_cue", "negative_cue", "recipe_delta", "engine_bias", "instrument_bias"
        ],
        value: str | dict[str, Any],
        evidence_count: int,
        confidence: float,
        source_summary: str,
        category: str | None = None,
        origin: Literal["local", "global_prior"] = "local",
    ) -> None:
        if rule_id in seen_rule_ids:
            return
        seen_rule_ids.add(rule_id)
        pinned = rule_id in pinned_set
        enabled = False if rule_id in disabled_set else True
        rules.append(
            LearnedRule(
                rule_id=rule_id,
                scope=scope,
                category=category,
                kind=kind,
                value=value,
                evidence_count=evidence_count,
                confidence=round(min(1.0, max(0.0, confidence)), 3),
                enabled=enabled,
                pinned=pinned,
                origin=origin,
                source_summary=source_summary,
                updated_at=now,
            )
        )

    # 1. Tag-derived rules (auto-activate when evidence_count >= MIN_TAG_EVIDENCE or pinned)
    for (mod, tid), st in sorted(mod_tag_stats.items(), key=lambda item: -item[1]["decayed"]):
        spec = FEEDBACK_TAGS[tid]
        count = int(st["count"])
        conf = min(0.95, st["decayed"] / (st["decayed"] + 2.0))
        scope: Literal["global", "sfx", "bgm", "category"] = "bgm" if mod == "bgm" else "sfx"

        pos_id = f"pos:{mod}:{tid}"
        neg_id = f"neg:{mod}:{tid}"
        rec_id = f"recipe:{mod}:{tid}"

        if spec.positive_cue and (count >= MIN_TAG_EVIDENCE or pos_id in pinned_set):
            _add_rule(
                rule_id=pos_id,
                scope=scope,
                kind="positive_cue",
                value=spec.positive_cue,
                evidence_count=count,
                confidence=conf,
                source_summary=f"'{spec.label_ko}' 피드백 {count}회 기반 자동 반영",
            )
        if spec.negative_cue and (count >= MIN_TAG_EVIDENCE or neg_id in pinned_set):
            _add_rule(
                rule_id=neg_id,
                scope=scope,
                kind="negative_cue",
                value=spec.negative_cue,
                evidence_count=count,
                confidence=conf,
                source_summary=f"'{spec.label_ko}' 피드백 {count}회 기반 배제 조건",
            )
        if (
            spec.recipe_delta
            and mod == "sfx"
            and (count >= MIN_TAG_EVIDENCE or rec_id in pinned_set)
        ):
            _add_rule(
                rule_id=rec_id,
                scope="sfx",
                kind="recipe_delta",
                value=dict(spec.recipe_delta),
                evidence_count=count,
                confidence=conf,
                source_summary=f"'{spec.label_ko}' 피드백 {count}회 기반 SFX DSP 자동 보정",
            )
        if spec.engine_hint and count >= MIN_TAG_EVIDENCE:
            _add_rule(
                rule_id=f"engine:{mod}:{tid}",
                scope=scope,
                kind="engine_bias",
                value=spec.engine_hint,
                evidence_count=count,
                confidence=conf,
                source_summary=f"'{spec.label_ko}' 피드백 {count}회 기반 엔진 추천 힌트",
            )

    # 2. DSP Edit Habit rules (activate when >= MIN_HABIT_EVIDENCE repeated edits)
    habits_by_mod: dict[str, list[EditHabitEventRecord]] = {}
    for h in edit_habits:
        habits_by_mod.setdefault(h.modality, []).append(h)

    acoustic_targets: dict[str, dict[str, float]] = {}
    for mod, crests in approved_crests.items():
        if crests:
            acoustic_targets.setdefault(mod, {})["crest_factor_db"] = round(
                float(statistics.median(crests)), 2
            )

    for mod, h_list in habits_by_mod.items():
        scope_m: Literal["global", "sfx", "bgm", "category"] = "bgm" if mod == "bgm" else "sfx"
        short_ratios = [
            h.duration_ratio
            for h in h_list
            if h.duration_ratio is not None and h.duration_ratio < 0.75
        ]
        if len(short_ratios) >= MIN_HABIT_EVIDENCE or f"habit:{mod}:short_tail" in pinned_set:
            med_ratio = round(float(statistics.median(short_ratios)) if short_ratios else 0.65, 3)
            acoustic_targets.setdefault(mod, {})["duration_scale"] = med_ratio
            _add_rule(
                rule_id=f"habit:{mod}:short_tail",
                scope=scope_m,
                kind="positive_cue",
                value="concise tight ending, short controlled tail",
                evidence_count=len(short_ratios),
                confidence=min(0.92, len(short_ratios) / (len(short_ratios) + 2.0)),
                source_summary=(
                    f"승인 전 끝점 트리밍(평균 길이 {int(med_ratio * 100)}%) "
                    f"습관 {len(short_ratios)}회 기반"
                ),
            )
            if mod == "sfx":
                _add_rule(
                    rule_id=f"habit_recipe:{mod}:short_tail",
                    scope="sfx",
                    kind="recipe_delta",
                    value={"room_mix_mult": 0.72, "decay_mult": 1.2},
                    evidence_count=len(short_ratios),
                    confidence=min(0.92, len(short_ratios) / (len(short_ratios) + 2.0)),
                    source_summary=(
                        f"짧은 테일 트리밍 습관 {len(short_ratios)}회 기반 SFX 감쇠 보정"
                    ),
                )

        lp_vals = [h.applied_lowpass_hz for h in h_list if h.applied_lowpass_hz is not None]
        if len(lp_vals) >= MIN_HABIT_EVIDENCE or f"habit:{mod}:lowpass" in pinned_set:
            med_lp = round(float(statistics.median(lp_vals)) if lp_vals else 6500.0, 1)
            acoustic_targets.setdefault(mod, {})["lowpass_hz"] = med_lp
            _add_rule(
                rule_id=f"habit:{mod}:lowpass",
                scope=scope_m,
                kind="recipe_delta" if mod == "sfx" else "positive_cue",
                value={"lowpass_hz": med_lp} if mod == "sfx" else "warm smooth top-end",
                evidence_count=len(lp_vals),
                confidence=min(0.9, len(lp_vals) / (len(lp_vals) + 2.0)),
                source_summary=f"로우패스({med_lp:.0f} Hz) 편집 습관 {len(lp_vals)}회 기반",
            )

        hp_vals = [h.applied_highpass_hz for h in h_list if h.applied_highpass_hz is not None]
        if len(hp_vals) >= MIN_HABIT_EVIDENCE or f"habit:{mod}:highpass" in pinned_set:
            med_hp = round(float(statistics.median(hp_vals)) if hp_vals else 85.0, 1)
            acoustic_targets.setdefault(mod, {})["highpass_hz"] = med_hp
            _add_rule(
                rule_id=f"habit:{mod}:highpass",
                scope=scope_m,
                kind="recipe_delta" if mod == "sfx" else "positive_cue",
                value={"highpass_hz": med_hp} if mod == "sfx" else "clean tight low-end",
                evidence_count=len(hp_vals),
                confidence=min(0.9, len(hp_vals) / (len(hp_vals) + 2.0)),
                source_summary=f"하이패스({med_hp:.0f} Hz) 저역 정리 습관 {len(hp_vals)}회 기반",
            )

    # 3. Preserve manually pinned rules that might not have fresh counts yet
    for pid in pinned_set:
        if pid not in seen_rule_ids and pid in existing_by_id:
            prev = existing_by_id[pid]
            rules.append(
                prev.model_copy(
                    update={
                        "pinned": True,
                        "enabled": pid not in disabled_set,
                        "updated_at": now,
                    }
                )
            )
            seen_rule_ids.add(pid)

    # 4. Merge cached Global Preference Hub priors (local rules take precedence!)
    if global_priors and isinstance(global_priors.get("rules"), list):
        genre_low = genre_hint.strip().lower()
        for raw_g in global_priors["rules"]:
            try:
                g_conf = float(raw_g.get("confidence", 0.0))
                if g_conf < GLOBAL_PRIOR_MIN_CONFIDENCE:
                    continue
                g_genre = str(raw_g.get("genre", "")).strip().lower()
                if g_genre and genre_low and g_genre not in genre_low and genre_low not in g_genre:
                    continue
                g_id = f"global:{raw_g['rule_id']}"
                # Do not duplicate identical cue already learned locally
                g_val = raw_g["value"]
                if any(
                    r.origin == "local" and r.kind == raw_g["kind"] and r.value == g_val
                    for r in rules
                ):
                    continue
                _add_rule(
                    rule_id=g_id,
                    scope=raw_g.get("scope", "sfx"),
                    category=raw_g.get("category"),
                    kind=raw_g["kind"],
                    value=g_val,
                    evidence_count=int(raw_g.get("evidence_count", 5)),
                    confidence=g_conf,
                    origin="global_prior",
                    source_summary=str(
                        raw_g.get("source_summary") or "글로벌 집단 지성 스냅샷 기반"
                    ),
                )
            except Exception:
                continue

    # 5. Smoothed engine win-rate statistics per modality (Beta(2, 2) prior)
    engine_stats: dict[str, list[EngineStat]] = {}
    for mod, prov_map in eng_raw.items():
        stats_list: list[EngineStat] = []
        for prov_id, counts in prov_map.items():
            app_c = counts["approved"]
            rej_c = counts["rejected"]
            imp_c = counts["implicit_losses"]
            win_rate = round((app_c + 2.0) / (app_c + rej_c + 0.4 * imp_c + 4.0), 4)
            stats_list.append(
                EngineStat(
                    provider_id=prov_id,
                    approved=app_c,
                    rejected=rej_c,
                    implicit_losses=imp_c,
                    win_rate=win_rate,
                )
            )
        stats_list.sort(key=lambda s: (-s.win_rate, -s.approved, s.provider_id))
        engine_stats[mod] = stats_list

    # 6. Instrument approval scores (-1.0 .. +1.0)
    instrument_scores: dict[str, float] = {}
    for inst_name, cnt in inst_counts.items():
        total = cnt["pos"] + cnt["neg"] + 2.0
        instrument_scores[inst_name] = round((cnt["pos"] - cnt["neg"]) / total, 3)

    return PreferenceProfile(
        schema_version=1,
        enabled=existing_profile.enabled,
        total_reviews=len(reviews),
        active_pairs=len(active_pairs),
        tag_counts=tag_counts,
        learned_rules=rules,
        disabled_rule_ids=sorted(disabled_set),
        pinned_rule_ids=sorted(pinned_set),
        acoustic_targets=acoustic_targets,
        engine_stats=engine_stats,
        instrument_scores=instrument_scores,
        updated_at=now,
    )


def select_active_rules_for_generation(
    profile: PreferenceProfile | None,
    *,
    modality: Modality = "sfx",
    category: str | None = None,
) -> dict[str, Any]:
    """Select active positive/negative cues, recipe deltas, and engine hints for generation."""
    empty = {
        "positive_cues": [],
        "negative_cues": [],
        "recipe_deltas": {},
        "local_rules_applied": [],
        "global_rules_applied": [],
        "disabled_rule_ids": list(profile.disabled_rule_ids) if profile else [],
        "recommended_engine_hint": None,
    }
    if profile is None or not profile.enabled:
        return empty

    matching: list[LearnedRule] = []
    for rule in profile.learned_rules:
        if not rule.enabled:
            continue
        if rule.scope == "global":
            matching.append(rule)
        elif rule.scope == modality or (modality == "ambience" and rule.scope == "sfx"):
            matching.append(rule)
        elif rule.scope == "category" and category and rule.category == category:
            matching.append(rule)

    # Local rules prioritized before global priors, then pinned, then confidence
    matching.sort(
        key=lambda r: (
            0 if r.origin == "local" else 1,
            0 if r.pinned else 1,
            -r.confidence,
            -r.evidence_count,
        )
    )

    pos_cues: list[str] = []
    neg_cues: list[str] = []
    recipe_deltas: dict[str, Any] = {}
    local_applied: list[dict[str, Any]] = []
    global_applied: list[dict[str, Any]] = []
    engine_hint: str | None = None

    def _track(rule: LearnedRule) -> None:
        item = {
            "rule_id": rule.rule_id,
            "kind": rule.kind,
            "value": rule.value,
            "confidence": rule.confidence,
            "evidence_count": rule.evidence_count,
            "origin": rule.origin,
            "source_summary": rule.source_summary,
        }
        if rule.origin == "local":
            local_applied.append(item)
        else:
            global_applied.append(item)

    for rule in matching:
        if rule.kind == "positive_cue" and isinstance(rule.value, str):
            if rule.value not in pos_cues and len(pos_cues) < 3:
                pos_cues.append(rule.value)
                _track(rule)
        elif rule.kind == "negative_cue" and isinstance(rule.value, str):
            if rule.value not in neg_cues and len(neg_cues) < 4:
                neg_cues.append(rule.value)
                _track(rule)
        elif rule.kind == "recipe_delta" and isinstance(rule.value, dict):
            applied_any = False
            for k, v in rule.value.items():
                if k not in recipe_deltas:
                    recipe_deltas[k] = v
                    applied_any = True
            if applied_any:
                _track(rule)
        elif rule.kind == "engine_bias" and isinstance(rule.value, str) and engine_hint is None:
            engine_hint = rule.value
            _track(rule)

    return {
        "positive_cues": pos_cues,
        "negative_cues": neg_cues,
        "recipe_deltas": recipe_deltas,
        "local_rules_applied": local_applied,
        "global_rules_applied": global_applied,
        "disabled_rule_ids": list(profile.disabled_rule_ids),
        "recommended_engine_hint": engine_hint,
    }


def promote_rule_to_bible_updates(rule: LearnedRule, bible: AudioBible) -> dict[str, Any]:
    """Convert an approved learned rule into safe AudioBible update keyword arguments."""
    if rule.kind == "positive_cue" and isinstance(rule.value, str):
        existing_tones = list(bible.tone_keywords)
        if rule.value not in existing_tones:
            existing_tones.append(rule.value)
        return {"tone_keywords": existing_tones}
    if rule.kind == "negative_cue" and isinstance(rule.value, str):
        note = bible.attack_and_reverb_notes.strip()
        addition = f"avoid: {rule.value}"
        if addition not in note:
            new_note = f"{note}; {addition}" if note else addition
            return {"attack_and_reverb_notes": new_note}
        return {}
    if rule.kind == "recipe_delta" and isinstance(rule.value, dict):
        note = bible.attack_and_reverb_notes.strip()
        summary = ", ".join(f"{k}={v}" for k, v in rule.value.items())
        addition = f"preferred_dsp({summary})"
        if addition not in note:
            new_note = f"{note}; {addition}" if note else addition
            return {"attack_and_reverb_notes": new_note}
        return {}
    return {}
