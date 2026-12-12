"""Pydantic v2 domain models for SoundForge Agent."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ReviewStatus = Literal["unreviewed", "approved", "rejected"]
VersionKind = Literal["raw", "derived"]
QAVerdict = Literal["pass", "needs_review", "blocked"]
WorkerMode = Literal["local", "remote", "api"]
JobStatus = Literal["quoted", "pending", "running", "succeeded", "failed", "unknown_billing"]
EngineDetected = Literal["unity", "godot", "unreal", "web", "unknown"]
ArtStyle = Literal["pixel_retro", "stylized_2d", "stylized_3d", "realistic_3d", "minimal"]
TargetPlatform = Literal["pc_console", "mobile", "web", "cross_platform"]
SceneRole = Literal["town", "explore", "combat", "boss", "mystery", "ui", "cutscene", "ambience"]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class AudioBible(BaseModel):
    """Project-level sound style guide tracked in Git (.sound-agent/audio-bible.yaml)."""

    revision: int = 1
    project_name: str
    genre: str = ""
    tone_keywords: list[str] = Field(default_factory=list)
    materials_and_instruments: list[str] = Field(default_factory=list)
    attack_and_reverb_notes: str = ""
    forbidden_elements: list[str] = Field(
        default_factory=lambda: [
            "copyrighted artist names",
            "existing game OST titles",
            "real musician vocal imitations",
        ]
    )
    default_output_dir: str = "Assets/Audio"
    default_preset: str = "unity_3d_sfx"
    updated_at: str = Field(default_factory=utc_now_iso)


class BudgetConfig(BaseModel):
    """Spending guardrails for serverless GPU or paid API providers."""

    session_limit_usd: float = 5.0
    daily_limit_usd: float = 10.0
    require_quote_approval: bool = True


class WorkerConfig(BaseModel):
    """Generation worker routing configuration (local -> LAN -> Modal -> optional API)."""

    mode: WorkerMode = "local"
    worker_url: str = "http://127.0.0.1:8100"
    sfx_provider: str = "stable_audio_open_small"
    bgm_provider: str = "ace_step_1_5"
    fallback_sfx_provider: str | None = None


class HubConfig(BaseModel):
    """Global Preference Hub synchronization and privacy configuration."""

    enabled: bool = True
    hub_url: str = ""
    share_anonymous_signals: bool = True
    share_generated_audio_for_training: bool = False
    auto_sync: bool = False


class ProjectConfig(BaseModel):
    """Project configuration stored in .sound-agent/config.yaml (never stores API secrets)."""

    schema_version: int = 1
    commercial_only: bool = True
    default_output_dir: str = "Assets/Audio"
    default_preset: str = "unity_3d_sfx"
    worker: WorkerConfig = Field(default_factory=WorkerConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    hub: HubConfig = Field(default_factory=HubConfig)


class ClippingRun(BaseModel):
    """Detected contiguous run of saturated samples indicating likely waveform clipping."""

    channel: int
    start_sample: int
    end_sample: int
    start_ms: float
    length_samples: int


class QAReport(BaseModel):
    """Quantitative audio inspection result."""

    id: str
    version_id: str
    verdict: QAVerdict
    decode_verified: bool
    peak_dbfs: float | None = None
    true_peak_dbtp: float | None = None
    lufs_i: float | None = None
    crest_factor_db: float | None = None
    band_energy_db: dict[str, float] = Field(default_factory=dict)
    spectrogram_rel_path: str | None = None
    clipping_suspected: bool = False
    inherited_clipping_warning: bool = False
    clipping_runs: list[ClippingRun] = Field(default_factory=list)
    leading_silence_ms: float | None = None
    leading_silence_candidate_ms: float | None = None
    loop_seam_diff_db: float | None = None
    is_all_silent: bool = False
    warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class ProcessOptions(BaseModel):
    """Non-destructive DSP edit parameters."""

    start_ms: float | None = None
    end_ms: float | None = None
    fade_in_ms: float | None = None
    fade_out_ms: float | None = None
    gain_db: float | None = None
    attenuate_peak_to_preset: bool = False
    loop_crossfade_ms: float | None = None
    target_lufs: float | None = None
    use_loudnorm: bool = False
    true_peak_limit_dbtp: float | None = None
    highpass_hz: float | None = None
    lowpass_hz: float | None = None
    eq_low_db: float | None = None
    eq_mid_db: float | None = None
    eq_high_db: float | None = None
    eq_low_hz: float = 120.0
    eq_mid_hz: float = 1200.0
    eq_high_hz: float = 4800.0
    comp_threshold_db: float | None = None
    comp_ratio: float | None = None
    comp_attack_ms: float = 10.0
    comp_release_ms: float = 120.0
    comp_makeup_db: float = 0.0
    deharsh_amount: float | None = None
    mono_below_hz: float | None = None
    room_size: float | None = None
    room_mix: float | None = None
    preset_id: str | None = None


class SetRecord(BaseModel):
    """Logical sound set grouping multiple distinct assets (e.g. sword_hit)."""

    id: str
    slug: str
    display_name: str = ""
    description: str = ""
    created_at: str


class AssetRecord(BaseModel):
    """Single sound slot within a set (e.g. sword_hit_02)."""

    id: str
    set_id: str
    slug: str
    role: str
    default_rel_path: str
    created_at: str


class VersionRecord(BaseModel):
    """Immutable raw or non-destructively derived audio version."""

    id: str
    asset_id: str
    parent_version_id: str | None = None
    seq_num: int
    kind: VersionKind
    display_name: str = ""
    rel_path: str
    sha256: str
    codec: str
    channels: int
    sample_rate: int
    bit_depth: int | None = None
    duration_ms: int
    preset_id: str | None = None
    preset_revision: str | None = None
    bible_revision: str | None = None
    prompt: str | None = None
    provider_id: str
    model_id: str | None = None
    license_id: str
    commercial_cleared: bool
    terms_url: str | None = None
    terms_checked_at: str | None = None
    edit_params: dict[str, Any] = Field(default_factory=dict)
    candidate_group_id: str | None = None
    sound_category: str = "general"
    review_status: ReviewStatus = "unreviewed"
    review_note: str = ""
    reviewed_at: str | None = None
    created_at: str


class ReviewEventRecord(BaseModel):
    """Audit event for explicit approve/reject decisions."""

    id: str
    version_id: str
    status: Literal["approved", "rejected"]
    note: str = ""
    tags: list[str] = Field(default_factory=list)
    warnings_at_review: list[str] = Field(default_factory=list)
    created_at: str


class ExportRecord(BaseModel):
    """Game project file deployment record."""

    id: str
    version_id: str
    asset_id: str
    target_rel_path: str
    target_sha256: str
    meta_preserved: bool
    preset_id: str
    exported_at: str


class AdoptionLogRecord(BaseModel):
    """In-game scene adoption and 7-day retention validation log."""

    id: str
    set_id: str | None = None
    asset_id: str | None = None
    version_id: str | None = None
    adopted_in_scene: bool
    retained_7d: bool | None = None
    work_seconds: int | None = None
    notes: str = ""
    recorded_at: str


class CandidateGenerationResult(BaseModel):
    """Per-candidate execution outcome inside a batch SFX/BGM generation job."""

    index: int
    asset_slug: str
    status: Literal["succeeded", "failed", "unknown_billing"]
    raw_version_id: str | None = None
    derived_version_id: str | None = None
    qa_verdict: QAVerdict | None = None
    cost_usd: float | None = None
    error: str | None = None


class JobRecord(BaseModel):
    """Generation quote, reservation, and execution ledger record."""

    id: str
    request_key: str
    quote_id: str | None = None
    provider_id: str
    model_id: str
    status: JobStatus
    estimated_usd: float = 0.0
    reserved_usd: float = 0.0
    actual_usd: float | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class BudgetSummary(BaseModel):
    """Current daily/session spending and active reservation summary."""

    daily_limit_usd: float
    session_limit_usd: float
    spent_today_usd: float
    reserved_pending_usd: float
    remaining_daily_usd: float


class PreferencePairRecord(BaseModel):
    """Pairwise preference record between a chosen winner and an unselected/rejected sibling."""

    id: str
    candidate_group_id: str
    sound_category: str = "general"
    modality: Literal["sfx", "bgm", "ambience"] = "sfx"
    winner_version_id: str
    loser_version_id: str
    winner_asset_id: str
    loser_asset_id: str
    source: Literal["explicit_reject", "implicit_sibling", "ab_compare"]
    weight: float = 1.0
    winner_tags: list[str] = Field(default_factory=list)
    loser_tags: list[str] = Field(default_factory=list)
    qa_diff: dict[str, float] = Field(default_factory=dict)
    invalidated_at: str | None = None
    created_at: str


class EditHabitEventRecord(BaseModel):
    """Extracted DSP editing delta between a raw version and its approved derived child."""

    id: str
    approved_version_id: str
    raw_version_id: str
    modality: Literal["sfx", "bgm", "ambience"] = "sfx"
    sound_category: str = "general"
    duration_ratio: float | None = None
    applied_highpass_hz: float | None = None
    applied_lowpass_hz: float | None = None
    applied_room_mix: float | None = None
    trimmed_leading_ms: float | None = None
    created_at: str


class SyncOutboxRecord(BaseModel):
    """Pending anonymized telemetry payload queued for async Global Preference Hub upload."""

    id: str
    event_type: Literal["preference_pair", "edit_habit", "pair_invalidation", "review_signal"]
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    synced_at: str | None = None
    retry_count: int = 0
    last_error: str | None = None


class LearnedRule(BaseModel):
    """Transparent, user-togglable sound preference rule derived from feedback or global priors."""

    rule_id: str
    scope: Literal["global", "sfx", "bgm", "category"] = "sfx"
    category: str | None = None
    kind: Literal["positive_cue", "negative_cue", "recipe_delta", "engine_bias", "instrument_bias"]
    value: str | dict[str, Any]
    evidence_count: int = 1
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    enabled: bool = True
    pinned: bool = False
    origin: Literal["local", "global_prior"] = "local"
    source_summary: str = ""
    updated_at: str = Field(default_factory=utc_now_iso)


class EngineStat(BaseModel):
    """Smoothed approval win-rate statistics per generation provider."""

    provider_id: str
    approved: int = 0
    rejected: int = 0
    implicit_losses: int = 0
    win_rate: float = 0.5


class PreferenceProfile(BaseModel):
    """Project-shared preference profile persisted in `.sound-agent/preferences.yaml`."""

    schema_version: int = 1
    enabled: bool = True
    total_reviews: int = 0
    active_pairs: int = 0
    tag_counts: dict[str, int] = Field(default_factory=dict)
    learned_rules: list[LearnedRule] = Field(default_factory=list)
    disabled_rule_ids: list[str] = Field(default_factory=list)
    pinned_rule_ids: list[str] = Field(default_factory=list)
    acoustic_targets: dict[str, dict[str, float]] = Field(default_factory=dict)
    engine_stats: dict[str, list[EngineStat]] = Field(default_factory=dict)
    instrument_scores: dict[str, float] = Field(default_factory=dict)
    updated_at: str = Field(default_factory=utc_now_iso)


class PromptCompilationTrace(BaseModel):
    """Full transparency trace of how Audio Bible and learned preferences shaped a prompt."""

    base_prompt: str
    compiled_prompt: str
    negative_prompt: str | None = None
    sound_category: str = "general"
    bible_parts: list[str] = Field(default_factory=list)
    local_rules_applied: list[dict[str, Any]] = Field(default_factory=list)
    global_rules_applied: list[dict[str, Any]] = Field(default_factory=list)
    disabled_rule_ids: list[str] = Field(default_factory=list)
    recipe_deltas: dict[str, Any] = Field(default_factory=dict)
    recommended_engine_hint: str | None = None


class AudioSampleSummary(BaseModel):
    """Aggregate acoustic statistics sampled from existing audio assets in a game project."""

    sampled_files: int = 0
    common_sample_rate: int | None = None
    avg_duration_ms: float | None = None
    avg_lufs_i: float | None = None
    avg_crest_factor_db: float | None = None
    bright_ratio_db: float | None = None


class GameProfile(BaseModel):
    """Auto-inferred game genre, world setting, art style, and platform profile."""

    schema_version: int = 1
    engine_detected: EngineDetected = "unknown"
    primary_genre: str = "adventure_rpg"
    sub_genres: list[str] = Field(default_factory=list)
    setting_era: str = "high_fantasy"
    art_style: ArtStyle = "stylized_3d"
    target_platform: TargetPlatform = "pc_console"
    style_bucket_key: str = "adventure_rpg:high_fantasy:stylized_3d"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    mood_summary_ko: str = ""
    analyzed_docs: list[str] = Field(default_factory=list)
    analysis_backend: str = "local_heuristic"
    evidence: list[str] = Field(default_factory=list)
    audio_sample_summary: AudioSampleSummary = Field(default_factory=AudioSampleSummary)
    suggested_audio_bible: dict[str, Any] = Field(default_factory=dict)
    confirmed_by_user: bool = False
    updated_at: str = Field(default_factory=utc_now_iso)


class InstrumentPalette(BaseModel):
    """Recommended multi-stem instrument palette, musical scale, BPM, and room acoustics."""

    melody: list[str] = Field(default_factory=list)
    harmony: list[str] = Field(default_factory=list)
    bass: list[str] = Field(default_factory=list)
    percussion: list[str] = Field(default_factory=list)
    scale_name: str = "C major"
    scale_midi: list[int] = Field(default_factory=list)
    chords_midi: list[tuple[int, list[int]]] = Field(default_factory=list)
    bpm_range: tuple[int, int] = (96, 116)
    suggested_bpm: int = 108
    room_size: float = 0.52
    room_mix: float = 0.22


class SamplePackUpgrade(BaseModel):
    """Actionable commercial-safe CC0/CC BY sample pack recommendation for palette instruments."""

    pack_id: str
    display_name: str
    license_id: str
    requires_attribution: bool
    approx_size_mb: int
    installed: bool
    matching_instruments: list[str] = Field(default_factory=list)
    reason: str = ""


class MixingQualityProfile(BaseModel):
    """Game-tailored mixing, preset, and mastering guidance."""

    preset_id: str
    target_lufs: float | None = None
    highpass_hz: float | None = None
    lowpass_hz: float | None = None
    room_size: float | None = None
    room_mix: float | None = None
    notes: list[str] = Field(default_factory=list)


class SoundPlanRecommendation(BaseModel):
    """Tailored instrument, sample pack, engine, and mixing quality recommendation."""

    modality: Literal["sfx", "bgm", "ambience"]
    scene_role: SceneRole
    sound_category: str
    style_bucket_key: str
    recommended_engine: str
    fallback_engines: list[str] = Field(default_factory=list)
    engine_reason: str = ""
    instrument_palette: InstrumentPalette | None = None
    sample_pack_upgrades: list[SamplePackUpgrade] = Field(default_factory=list)
    mixing_profile: MixingQualityProfile
    suggested_prompt_en: str = ""
    rationale: list[str] = Field(default_factory=list)
    feedback_factors: list[str] = Field(default_factory=list)


class AudioEmbeddingRecord(BaseModel):
    """Cached audio texture embedding metadata (vector bytes stored in SQLite)."""

    id: str
    version_id: str
    model_key: str
    dim: int
    text_alignment: float | None = None
    created_at: str


class ReferenceAnchorRecord(BaseModel):
    """User-pinned golden reference asset representing desired game texture/quality."""

    id: str
    version_id: str
    modality: Literal["sfx", "bgm", "ambience"] = "sfx"
    sound_category: str = "general"
    note: str = ""
    created_at: str


class PreferenceModelRecord(BaseModel):
    """Trained lightweight Bradley-Terry pairwise preference weight vector metadata."""

    id: str
    scope_key: str
    embedding_model: str
    dim: int
    pair_count: int
    cv_accuracy: float | None = None
    trained_at: str


class CandidateRankingBreakdown(BaseModel):
    """Transparent scoring breakdown for a candidate evaluated by the Step 3 ranker."""

    index: int
    selected: bool
    rank: int | None = None
    total_score: float
    qa_score: float
    quality_score: float | None = None
    taste_score: float | None = None
    anchor_score: float | None = None
    text_alignment: float | None = None
    embedding_model: str = "acoustic_32d_v1"
    reason: str = ""
