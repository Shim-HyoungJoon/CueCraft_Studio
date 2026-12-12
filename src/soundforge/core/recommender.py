"""Multi-axis instrument palette, sample pack upgrade, engine, and mixing quality recommender."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from soundforge.core.models import (
    AudioBible,
    GameProfile,
    InstrumentPalette,
    MixingQualityProfile,
    PreferenceProfile,
    SamplePackUpgrade,
    SceneRole,
    SoundPlanRecommendation,
)
from soundforge.core.preferences import classify_sound_category
from soundforge.core.sync import load_cached_global_priors
from soundforge.core.translator import (
    translate_korean_with_dictionary,
    translate_sound_prompt,
)

Modality = Literal["sfx", "bgm", "ambience"]

_SETTING_PALETTES: dict[str, dict[str, Any]] = {
    "eastern_historical": {
        "melody": ["flute", "guqin", "pipa", "shamisen"],
        "harmony": ["shamisen", "guqin", "harp", "strings"],
        "bass": ["guqin", "cello", "upright_bass"],
        "percussion": ["taiko", "woodblock", "timpani"],
        "scale_name": "D minor pentatonic",
        "scale_midi": [62, 65, 67, 69, 72, 74, 77, 79],
        "chords_midi": [
            (50, [50, 57, 62]),
            (46, [46, 53, 58]),
            (48, [48, 55, 60]),
            (45, [45, 52, 57]),
        ],
        "bpm_range": (86, 118),
        "room_size": 0.60,
        "room_mix": 0.26,
        "sfx_descriptors": "organic forged steel, bamboo wood resonance, natural room",
    },
    "dark_fantasy": {
        "melody": ["violin", "horn", "cello", "flute"],
        "harmony": ["strings", "choir_pad", "brass", "piano"],
        "bass": ["cello", "sub_bass", "upright_bass"],
        "percussion": ["timpani", "taiko", "snare"],
        "scale_name": "A harmonic minor",
        "scale_midi": [69, 71, 72, 74, 76, 77, 80, 81],
        "chords_midi": [
            (45, [57, 60, 64]),
            (41, [53, 57, 60]),
            (38, [50, 53, 57]),
            (40, [52, 56, 59]),
        ],
        "bpm_range": (96, 138),
        "room_size": 0.66,
        "room_mix": 0.28,
        "sfx_descriptors": "heavy gritty forged metal, stone impact, grounded low-mid weight",
    },
    "cozy_pastoral": {
        "melody": ["flute", "kalimba", "piano", "music_box"],
        "harmony": ["acoustic_guitar", "harp", "piano", "celesta"],
        "bass": ["upright_bass", "cello"],
        "percussion": ["shaker", "woodblock"],
        "scale_name": "G major",
        "scale_midi": [67, 69, 71, 72, 74, 76, 79, 81],
        "chords_midi": [
            (43, [55, 59, 62]),
            (38, [50, 54, 57]),
            (40, [52, 55, 59]),
            (48, [60, 64, 67]),
        ],
        "bpm_range": (86, 108),
        "room_size": 0.46,
        "room_mix": 0.20,
        "sfx_descriptors": "warm acoustic wood, gentle soft transient, cozy natural ambience",
    },
    "cyberpunk_scifi": {
        "melody": ["synth_lead", "electric_piano", "bell"],
        "harmony": ["pad", "electric_piano", "synth_lead"],
        "bass": ["sub_bass", "bass"],
        "percussion": ["kick", "snare", "hihat", "clap"],
        "scale_name": "F minor",
        "scale_midi": [65, 67, 68, 70, 72, 75, 77],
        "chords_midi": [
            (41, [53, 56, 60]),
            (37, [49, 53, 56]),
            (44, [56, 60, 63]),
            (39, [51, 55, 58]),
        ],
        "bpm_range": (106, 134),
        "room_size": 0.70,
        "room_mix": 0.28,
        "sfx_descriptors": (
            "sleek futuristic servo, crisp plasma transient, clean digital precision"
        ),
    },
    "retro_8bit": {
        "melody": ["chiptune", "bell", "synth_lead"],
        "harmony": ["chiptune", "electric_piano"],
        "bass": ["sub_bass", "chiptune"],
        "percussion": ["kick", "snare", "hihat"],
        "scale_name": "C major",
        "scale_midi": [72, 74, 76, 79, 81, 84],
        "chords_midi": [
            (48, [60, 64, 67]),
            (43, [55, 59, 62]),
            (45, [57, 60, 64]),
            (41, [53, 57, 60]),
        ],
        "bpm_range": (124, 150),
        "room_size": 0.22,
        "room_mix": 0.07,
        "sfx_descriptors": "crisp retro arcade 8-bit chiptune punch, dry instant onset",
    },
    "gothic_horror": {
        "melody": ["music_box", "celesta", "violin"],
        "harmony": ["choir_pad", "strings", "pizzicato"],
        "bass": ["sub_bass", "cello"],
        "percussion": ["pizzicato", "timpani"],
        "scale_name": "D Dorian / minor",
        "scale_midi": [69, 70, 72, 74, 76, 77, 81],
        "chords_midi": [
            (38, [50, 53, 57]),
            (46, [58, 62, 65]),
            (43, [55, 58, 62]),
            (45, [57, 61, 64]),
        ],
        "bpm_range": (72, 96),
        "room_size": 0.78,
        "room_mix": 0.36,
        "sfx_descriptors": "eerie organic creak, sparse tense resonance, dark cavern room",
    },
    "modern_tactical": {
        "melody": ["electric_piano", "synth_lead", "piano"],
        "harmony": ["pad", "strings", "electric_piano"],
        "bass": ["sub_bass", "bass"],
        "percussion": ["kick", "snare", "hihat", "tom"],
        "scale_name": "E minor",
        "scale_midi": [64, 66, 67, 69, 71, 72, 74, 76],
        "chords_midi": [
            (40, [52, 55, 59]),
            (36, [48, 52, 55]),
            (38, [50, 54, 57]),
            (40, [52, 55, 59]),
        ],
        "bpm_range": (104, 128),
        "room_size": 0.35,
        "room_mix": 0.14,
        "sfx_descriptors": "dry tactical mechanical transient, realistic close-mic impact",
    },
    "high_fantasy": {
        "melody": ["piano", "flute", "violin", "horn"],
        "harmony": ["strings", "harp", "piano", "brass"],
        "bass": ["upright_bass", "cello"],
        "percussion": ["timpani", "shaker", "snare"],
        "scale_name": "C major",
        "scale_midi": [67, 69, 71, 72, 74, 76, 79, 81],
        "chords_midi": [
            (48, [60, 64, 67]),
            (43, [55, 59, 62]),
            (45, [57, 60, 64]),
            (41, [53, 57, 60]),
        ],
        "bpm_range": (96, 122),
        "room_size": 0.55,
        "room_mix": 0.24,
        "sfx_descriptors": "clear heroic steel and wood foley, balanced warm studio acoustics",
    },
}


def detect_scene_role(scene_or_prompt: str, modality: Modality = "bgm") -> SceneRole:
    """Detect game scene role from Korean/English prompt text."""
    low = scene_or_prompt.lower()
    if modality == "ambience":
        return "ambience"
    if any(k in low for k in ("boss", "final", "raid", "보스", "결전", "최종전")):
        return "boss"
    if any(
        k in low
        for k in (
            "combat",
            "battle",
            "fight",
            "sword",
            "slash",
            "parry",
            "explosion",
            "attack",
            "전투",
            "타격",
            "검",
            "패링",
            "폭발",
            "공격",
        )
    ):
        return "combat"
    if any(
        k in low
        for k in (
            "ui",
            "menu",
            "button",
            "click",
            "confirm",
            "coin",
            "pickup",
            "버튼",
            "메뉴",
            "클릭",
            "코인",
        )
    ):
        return "ui"
    if any(
        k in low
        for k in (
            "mystery",
            "horror",
            "ghost",
            "dungeon",
            "cave",
            "stealth",
            "신비",
            "공포",
            "던전",
            "동굴",
        )
    ):
        return "mystery"
    if any(
        k in low
        for k in (
            "town",
            "village",
            "tavern",
            "shop",
            "cozy",
            "calm",
            "home",
            "마을",
            "여관",
            "상점",
            "평화",
        )
    ):
        return "town"
    if any(
        k in low for k in ("cutscene", "ending", "title", "theme", "메인", "타이틀", "엔딩", "컷신")
    ):
        return "cutscene"
    if any(k in low for k in ("rain", "wind", "forest", "ambient", "바람", "비", "환경음")):
        return "ambience"
    return "explore"


def _infer_setting_override(text: str, profile: GameProfile) -> str:
    low = text.lower()
    if any(k in low for k in ("eastern", "wuxia", "samurai", "guqin", "shamisen", "동양", "무협")):
        return "eastern_historical"
    if any(k in low for k in ("retro", "pixel", "8-bit", "8bit", "chiptune", "레트로", "픽셀")):
        return "retro_8bit"
    if any(k in low for k in ("cyber", "scifi", "sci-fi", "space", "neon", "우주", "사이버")):
        return "cyberpunk_scifi"
    if any(k in low for k in ("horror", "ghost", "haunted", "music box", "공포", "유령", "오르골")):
        return "gothic_horror"
    return profile.setting_era if profile.setting_era in _SETTING_PALETTES else "high_fantasy"


def _rank_instruments(
    candidates: list[str],
    local_scores: dict[str, float],
    global_scores: dict[str, float],
    local_review_count: int,
) -> list[str]:
    """Blend global prior instrument weights with local approval scores (hierarchical Bayes)."""
    beta = local_review_count / float(local_review_count + 12.0)

    def _score(inst: str) -> float:
        g = float(global_scores.get(inst, 0.0))
        loc = float(local_scores.get(inst, 0.0))
        return (1.0 - beta) * g + beta * loc

    indexed = list(enumerate(candidates))
    # Preserve base order when scores are tied
    indexed.sort(key=lambda pair: (-_score(pair[1]), pair[0]))
    return [inst for _, inst in indexed]


def recommend_sound_plan(
    *,
    scene_or_prompt: str,
    modality: Modality = "bgm",
    game_profile: GameProfile | None = None,
    bible: AudioBible | None = None,
    preferences: PreferenceProfile | None = None,
    instruments_dir: Path | None = None,
    allow_cc_by: bool = True,
    home_dir: Path | None = None,
    worker_connected: bool | None = None,
) -> SoundPlanRecommendation:
    """Recommend tailored instruments, sample packs, engine, and mixing profile for a game."""
    profile = game_profile or GameProfile()
    scene_role = detect_scene_role(scene_or_prompt, modality=modality)
    role_str = "bgm" if modality == "bgm" else ("ambience" if modality == "ambience" else "sfx_3d")
    sound_category = classify_sound_category(scene_or_prompt, role=role_str)
    setting = _infer_setting_override(scene_or_prompt, profile)
    tpl = _SETTING_PALETTES.get(setting, _SETTING_PALETTES["high_fantasy"])

    rationale: list[str] = [
        (
            f"게임 프로필: {profile.primary_genre} / {setting} / "
            f"{profile.art_style} ({profile.target_platform})"
        ),
        f"감지된 씬 역할: {scene_role} (카테고리: {sound_category})",
    ]
    feedback_factors: list[str] = []

    # Load optional cached Global Priors for style bucket
    global_priors = load_cached_global_priors(home_dir) or {}
    bucket_priors = (global_priors.get("style_buckets") or {}).get(profile.style_bucket_key, {})
    global_inst_weights: dict[str, float] = bucket_priors.get("instrument_weights") or {}
    local_inst_scores = preferences.instrument_scores if preferences else {}
    local_rev_count = preferences.total_reviews if preferences else 0

    # 1. Build multi-stem instrument palette for BGM / Ambience
    palette: InstrumentPalette | None = None
    sample_upgrades: list[SamplePackUpgrade] = []
    if modality in ("bgm", "ambience"):
        mel = list(tpl["melody"])
        har = list(tpl["harmony"])
        bas = list(tpl["bass"])
        prc = list(tpl["percussion"])
        bpm_lo, bpm_hi = tpl["bpm_range"]
        room_size = float(tpl["room_size"])
        room_mix = float(tpl["room_mix"])

        # Scene-role dynamic adjustments
        if scene_role == "boss":
            bpm_lo, bpm_hi = max(124, bpm_lo + 18), max(144, bpm_hi + 16)
            if "taiko" not in prc and setting != "retro_8bit":
                prc.insert(0, "taiko")
            if "timpani" not in prc and setting not in ("retro_8bit", "cyberpunk_scifi"):
                prc.append("timpani")
            rationale.append("보스전 긴장감을 위해 BPM 상향 및 강타 퍼커션 강화")
        elif scene_role == "combat":
            bpm_lo, bpm_hi = max(116, bpm_lo + 10), max(136, bpm_hi + 10)
            rationale.append("전투 리듬감을 위해 템포와 타악기 비중 상향")
        elif scene_role == "town":
            bpm_lo, bpm_hi = min(bpm_lo, 88), min(bpm_hi, 104)
            room_mix = min(room_mix, 0.22)
            rationale.append("마을/휴식 씬에 맞춰 차분한 템포와 따뜻한 공간감 설정")
        elif scene_role == "mystery":
            bpm_lo, bpm_hi = min(bpm_lo, 78), min(bpm_hi, 96)
            room_size = min(0.85, room_size + 0.14)
            room_mix = min(0.42, room_mix + 0.08)
            if "music_box" not in mel:
                mel.append("music_box")
            rationale.append("신비/공포 분위기 강화를 위해 룸 크기 확장 및 오르골/벨 계열 보강")

        # Art-style timbral adjustments
        if profile.art_style == "pixel_retro":
            if "chiptune" not in mel:
                mel.insert(0, "chiptune")
            if "sub_bass" not in bas:
                bas.insert(0, "sub_bass")
            room_size = min(room_size, 0.28)
            room_mix = min(room_mix, 0.10)
            rationale.append("pixel_retro 아트 스타일에 맞춰 chiptune 리드 및 건조한 리버브 적용")

        # Apply hierarchical feedback ranking (Global Prior + Local Approval Scores)
        mel = _rank_instruments(mel, local_inst_scores, global_inst_weights, local_rev_count)
        har = _rank_instruments(har, local_inst_scores, global_inst_weights, local_rev_count)
        bas = _rank_instruments(bas, local_inst_scores, global_inst_weights, local_rev_count)
        prc = _rank_instruments(prc, local_inst_scores, global_inst_weights, local_rev_count)
        if local_inst_scores:
            top_favs = [
                k for k, v in sorted(local_inst_scores.items(), key=lambda x: -x[1]) if v > 0.15
            ][:3]
            if top_favs:
                feedback_factors.append(
                    f"로컬 승인률 높은 선호 악기 우선 반영: {', '.join(top_favs)}"
                )

        suggested_bpm = int(round((bpm_lo + bpm_hi) / 2.0))
        palette = InstrumentPalette(
            melody=mel[:3],
            harmony=har[:3],
            bass=bas[:2],
            percussion=prc[:3],
            scale_name=str(tpl["scale_name"]),
            scale_midi=list(tpl["scale_midi"]),
            chords_midi=list(tpl["chords_midi"]),
            bpm_range=(bpm_lo, bpm_hi),
            suggested_bpm=suggested_bpm,
            room_size=round(room_size, 3),
            room_mix=round(room_mix, 3),
        )

        # 2. Sample pack advice omitted (standardized on Stable Audio + ACE-Step)
        _ = (instruments_dir, allow_cc_by)

    # 3. Engine routing (standardized on 2 commercial-safe AI models)
    too_synth_count = preferences.tag_counts.get("too_synthetic", 0) if preferences else 0

    if modality in ("sfx", "ambience"):
        rec_engine = "stable_audio_open_small"
        fallbacks: list[str] = []
        eng_reason = (
            "상업 안전 AI SFX 모델(Stable Audio Open Small)로 "
            "자연어 텍스처·질감·UI·환경음을 고퀄리티로 생성합니다."
        )
        if too_synth_count >= 2:
            feedback_factors.append(
                f"'텍스처 인위적' 피드백 {too_synth_count}회 반영 → 자연스러운 폴리 질감 강화"
            )
        if worker_connected is False:
            rationale.append(
                "워커가 오프라인입니다. 설정 → 워커 설정에서 로컬/Modal 워커를 연결하세요."
            )
    else:
        rec_engine = "ace_step_1_5"
        fallbacks = []
        eng_reason = (
            "상업 안전 AI BGM 모델(ACE-Step 1.5, MIT)로 "
            "게임 장르·장면에 맞는 풀트랙 BGM을 생성합니다."
        )
        if worker_connected is False:
            rationale.append(
                "BGM 생성을 위해 Modal GPU 워커(deploy/modal_worker.py) 연결이 필요합니다."
            )

    # 4. Platform & preference-aware Mixing Quality Profile
    mixing_notes: list[str] = []
    if modality == "bgm":
        preset_id = "bgm_loop"
        target_lufs: float | None = -14.0
        hp_hz: float | None = 30.0
    elif modality == "ambience":
        preset_id = "ambience_loop"
        target_lufs = -20.0
        hp_hz = 40.0
    else:
        preset_id = (
            "sfx_2d_ui"
            if scene_role == "ui" or profile.art_style in ("pixel_retro", "minimal")
            else "unity_3d_sfx"
        )
        target_lufs = None
        hp_hz = 35.0

    lp_hz: float | None = None
    mix_room_size = palette.room_size if palette else 0.30
    mix_room_mix = palette.room_mix if palette else 0.12

    if profile.target_platform == "mobile":
        hp_hz = max(hp_hz or 0.0, 80.0)
        if target_lufs is not None:
            target_lufs = min(-13.0, target_lufs + 1.0)
        mixing_notes.append("모바일 스피커 최적화: 80Hz 이하 초저역 정리 및 중역 명료도 우선")
    elif profile.art_style == "pixel_retro":
        mix_room_mix = min(mix_room_mix, 0.08)
        mixing_notes.append("레트로/픽셀 선명도 유지: 리버브 최소화 및 즉각적 어택 보존")
    elif profile.art_style == "realistic_3d":
        mixing_notes.append(
            "3D 공간 오디오: 48kHz Mono(SFX) / 넓은 다이내믹 레인지 및 True Peak -1.0 dBTP"
        )

    # Apply learned acoustic targets from Step 1 DSP habits
    ac_targets = preferences.acoustic_targets.get(modality, {}) if preferences else {}
    if "lowpass_hz" in ac_targets:
        lp_hz = float(ac_targets["lowpass_hz"])
        feedback_factors.append(f"학습된 로우패스 습관 반영: {lp_hz:.0f} Hz")
    if "highpass_hz" in ac_targets:
        hp_hz = float(ac_targets["highpass_hz"])
        feedback_factors.append(f"학습된 하이패스 습관 반영: {hp_hz:.0f} Hz")
    if "duration_scale" in ac_targets:
        mixing_notes.append(
            "이전 트리밍 습관 기반 권장 길이 비율: "
            f"원본 대비 ~{int(ac_targets['duration_scale'] * 100)}%"
        )
        feedback_factors.append("짧은 테일 트리밍 편집 습관 반영")

    mixing_profile = MixingQualityProfile(
        preset_id=preset_id,
        target_lufs=target_lufs,
        highpass_hz=hp_hz,
        lowpass_hz=lp_hz,
        room_size=round(mix_room_size, 3),
        room_mix=round(mix_room_mix, 3),
        notes=mixing_notes,
    )

    # 5. Compose an enriched English starter prompt tailored to the game & scene
    if modality == "sfx":
        suggested_prompt = (
            f"{scene_or_prompt.strip()}, {tpl['sfx_descriptors']}, "
            f"{profile.art_style.replace('_', ' ')} game sfx"
        )
    else:
        inst_preview = (
            ", ".join(palette.melody[:2] + palette.harmony[:1] + palette.percussion[:1])
            if palette
            else ""
        )
        bpm_txt = f"{palette.suggested_bpm} BPM" if palette else ""
        suggested_prompt = (
            f"{setting.replace('_', ' ')} {scene_role} game {modality}, "
            f"{inst_preview}, {bpm_txt}, loopable instrumental"
        ).strip(", ")

    if bible and bible.genre:
        rationale.append(f"Audio Bible 기준 장르 연동: {bible.genre}")

    return SoundPlanRecommendation(
        modality=modality,
        scene_role=scene_role,
        sound_category=sound_category,
        style_bucket_key=profile.style_bucket_key,
        recommended_engine=rec_engine,
        fallback_engines=fallbacks,
        engine_reason=eng_reason,
        instrument_palette=palette,
        sample_pack_upgrades=sample_upgrades,
        mixing_profile=mixing_profile,
        suggested_prompt_en=suggested_prompt,
        rationale=rationale,
        feedback_factors=feedback_factors,
    )


_PROVIDER_LABELS_KO: dict[str, str] = {
    "stable_audio_open_small": "Stable Audio Open Small (빠른 AI SFX)",
    "stable_audio_open_1_0": "Stable Audio Open 1.0 (고품질 스튜디오 SFX·환경음)",
    "ace_step_1_5": "ACE-Step 1.5 XL-SFT (최고품질 AI BGM)",
}

_BGM_CUES: tuple[str, ...] = (
    "bgm",
    "music",
    "theme",
    "soundtrack",
    "ost",
    "melody",
    "orchestra",
    "boss battle",
    "battle theme",
    "village",
    "tavern",
    "title screen",
    "ending theme",
    "chiptune",
    "lo-fi",
    "lofi",
    "loopable",
    "배경음",
    "배경음악",
    "브금",
    "테마",
    "보스전",
    "전투곡",
    "마을",
    "여관",
    "필드",
    "타이틀",
    "엔딩",
    "오케스트라",
    "멜로디",
    "작곡",
    "노래",
    "음악",
    "bpm",
)

_AMBIENCE_CUES: tuple[str, ...] = (
    "ambience",
    "ambient",
    "atmosphere",
    "rain",
    "forest",
    "wind",
    "ocean",
    "waves",
    "campfire",
    "환경음",
    "배경소음",
    "빗소리",
    "비 오는",
    "숲속",
    "바람 소리",
    "파도",
    "모닥불",
    "새소리",
)

_SFX_STRONG_CUES: tuple[str, ...] = (
    "sfx",
    "sound effect",
    "click",
    "button",
    "parry",
    "slash",
    "hit",
    "impact",
    "explosion",
    "gunshot",
    "laser",
    "coin",
    "footstep",
    "whoosh",
    "효과음",
    "소리",
    "타격",
    "패링",
    "베기",
    "클릭",
    "버튼",
    "코인",
    "폭발",
    "발소리",
    "발걸음",
    "총소리",
)


def infer_modality_from_prompt(prompt: str) -> Modality:
    """Automatically classify whether a natural-language prompt asks for SFX, BGM, or Ambience."""
    low = (prompt or "").strip().lower()
    if any(k in low for k in _BGM_CUES):
        return "bgm"
    has_amb = any(k in low for k in _AMBIENCE_CUES)
    has_strong_sfx = any(k in low for k in _SFX_STRONG_CUES)
    if has_amb and not has_strong_sfx:
        return "ambience"
    if has_amb and any(k in low for k in ("loop", "루프", "환경음", "배경")):
        return "ambience"
    return "sfx"


def enrich_prompt_for_generation(prompt: str, *, modality: Modality) -> tuple[str, str]:
    """Enrich Korean prompts into sound-design English + clean ASCII slug; keep English intact."""
    return translate_korean_with_dictionary(prompt, modality=modality)


_BGM_QUALITY_LABELS_KO: dict[str, str] = {
    "ultra": "최고품질 마스터 (XL-SFT · 50스텝 · CFG)",
    "high": "고품질 스튜디오 (SFT · 45스텝 · CFG)",
    "fast": "빠른 초안 (XL-Turbo · 8스텝)",
}


def route_prompt_automatically(
    *,
    prompt: str,
    game_profile: GameProfile | None = None,
    bible: AudioBible | None = None,
    preferences: PreferenceProfile | None = None,
    worker_connected: bool = False,
    worker_sfx_models: set[str] | None = None,
    worker_bgm_models: set[str] | None = None,
    duration_sec: float | None = None,
    modality_override: Modality | None = None,
    provider_override: str | None = None,
    preset_id: str | None = None,
    set_slug: str | None = None,
    bpm: int | None = None,
    loop_crossfade_ms: float | None = None,
    oversample_factor: int | None = None,
    quality_mode: Literal["ultra", "high", "fast"] | None = None,
    has_learned_ranker: bool = False,
    llm_http_client: Any | None = None,
) -> dict[str, Any]:
    """Translate prompt + route cleanly to Stable Audio Open Small (SFX) or ACE-Step 1.5 (BGM)."""
    _ = (preferences, worker_sfx_models, worker_bgm_models, has_learned_ranker)

    default_modality: Modality = modality_override or infer_modality_from_prompt(prompt)
    tr = translate_sound_prompt(
        prompt,
        default_modality=default_modality,
        modality_override=modality_override,
        llm_http_client=llm_http_client,
    )
    modality: Modality = modality_override or tr["modality"]
    enriched_prompt = str(tr["prompt_en"])
    eff_slug = (set_slug or "").strip() or str(tr["set_slug"])
    translator_backend = str(tr.get("translator_backend") or "local_dict")
    eff_quality_mode: Literal["ultra", "high", "fast"] = (
        quality_mode if quality_mode in ("ultra", "high", "fast") else "ultra"
    )
    q_label = _BGM_QUALITY_LABELS_KO[eff_quality_mode]

    low = f"{prompt} {enriched_prompt}".lower()
    is_ui = any(
        k in low
        for k in ("ui", "button", "click", "menu", "coin", "pickup", "버튼", "클릭", "코인", "메뉴")
    )
    is_long_sfx = any(
        k in low
        for k in ("explosion", "spell", "magic", "roar", "thunder", "폭발", "마법", "포효", "천둥")
    )

    if provider_override:
        selected_provider = provider_override
        job_kind: Literal["sfx", "bgm"] = "bgm" if selected_provider == "ace_step_1_5" else "sfx"
        reason_ko = (
            f"직접 선택한 {_PROVIDER_LABELS_KO.get(selected_provider, selected_provider)}로 "
            "생성합니다."
        )
    elif modality == "bgm":
        job_kind = "bgm"
        selected_provider = "ace_step_1_5"
        reason_ko = (
            f"BGM 요청으로 판단해 ACE-Step 1.5 [{q_label}] + 스튜디오 마스터링을 자동 선택했습니다."
            if worker_connected
            else f"BGM 요청으로 판단해 ACE-Step 1.5 [{q_label}]을 선택했습니다 "
            "(생성 전 Modal GPU 워커 연결 필요)."
        )
    elif modality == "ambience":
        job_kind = "sfx"
        wants_long_amb = duration_sec is not None and float(duration_sec) > 11.0
        selected_provider = "stable_audio_open_1_0" if wants_long_amb else "stable_audio_open_small"
        reason_ko = (
            "장시간 자연·환경음 요청으로 판단해 Stable Audio Open 1.0 (최대 47초 · 고품질)을 "
            "자동 선택했습니다."
            if wants_long_amb
            else "자연·환경음 요청으로 판단해 Stable Audio Open Small AI 모델을 자동 선택했습니다."
        )
    else:
        job_kind = "sfx"
        wants_long_sfx = duration_sec is not None and float(duration_sec) > 11.0
        selected_provider = "stable_audio_open_1_0" if wants_long_sfx else "stable_audio_open_small"
        reason_ko = (
            "효과음 요청으로 판단해 Stable Audio AI 모델을 자동 선택했습니다."
            if worker_connected
            else "효과음 요청으로 판단해 Stable Audio AI 모델을 선택했습니다 "
            "(워커 연결 필요)."
        )

    # Smart preset selection (lossless 24-bit WAV studio master by default for BGM)
    wants_ogg_loop = (loop_crossfade_ms is not None and float(loop_crossfade_ms) > 0) or (
        "ogg" in low
    )
    if preset_id:
        eff_preset = preset_id
    elif modality == "bgm":
        eff_preset = "bgm_loop" if wants_ogg_loop else "bgm_master_wav"
    elif modality == "ambience":
        eff_preset = "ambience_loop"
    elif is_ui:
        eff_preset = "sfx_2d_ui"
    else:
        eff_preset = (bible.default_preset if bible else None) or "unity_3d_sfx"

    # Smart duration selection (36s default for BGM so ACE-Step develops full phrasing)
    sug_dur = tr.get("suggested_duration_sec")
    if duration_sec is not None and duration_sec > 0:
        eff_duration = float(duration_sec)
    elif sug_dur is not None:
        max_d = (
            47.0
            if selected_provider == "stable_audio_open_1_0"
            else (11.0 if job_kind == "sfx" else 180.0)
        )
        min_d = 0.5 if job_kind == "sfx" else 24.0
        eff_duration = max(min_d, min(max_d, float(sug_dur)))
    elif modality == "bgm":
        eff_duration = 36.0
    elif modality == "ambience":
        eff_duration = 8.0
    elif is_ui:
        eff_duration = 0.6
    elif is_long_sfx:
        eff_duration = 2.4
    else:
        eff_duration = 1.5

    eff_bpm = bpm if bpm is not None else (tr.get("suggested_bpm") if job_kind == "bgm" else None)
    eff_oversample = max(1, min(3, int(oversample_factor))) if oversample_factor is not None else 1
    # Do not force beat-unaligned 1000ms loop overlap unless user explicitly requested one
    eff_loop_ms = (
        float(loop_crossfade_ms)
        if (loop_crossfade_ms is not None and float(loop_crossfade_ms) > 0)
        else None
    )

    return {
        "modality": modality,
        "job_kind": job_kind,
        "provider_key": selected_provider,
        "provider_label_ko": _PROVIDER_LABELS_KO.get(selected_provider, selected_provider),
        "preset_id": eff_preset,
        "duration_sec": eff_duration,
        "set_slug": eff_slug,
        "original_prompt": prompt.strip(),
        "enriched_prompt": enriched_prompt,
        "translator_backend": translator_backend,
        "bpm": eff_bpm,
        "loop_crossfade_ms": eff_loop_ms,
        "oversample_factor": eff_oversample,
        "quality_mode": eff_quality_mode if job_kind == "bgm" else None,
        "quality_label_ko": q_label if job_kind == "bgm" else None,
        "worker_connected": worker_connected,
        "reason_ko": reason_ko,
        "style_bucket_key": game_profile.style_bucket_key if game_profile else "",
    }
