"""Read-only game project scanner and automatic GameProfile / AudioBible inference engine."""

from __future__ import annotations

import os
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from soundforge.core.gdd import analyze_gdd_with_gemini
from soundforge.core.models import (
    ArtStyle,
    AudioBible,
    AudioSampleSummary,
    EngineDetected,
    GameProfile,
    TargetPlatform,
    utc_now_iso,
)
from soundforge.core.qa import decode_audio_samples, measure_lufs_optional, probe_audio_metadata
from soundforge.synth.dsp_ops import measure_band_energies_db, measure_crest_factor_db

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".sound-agent",
        "Library",
        "Temp",
        "Obj",
        "Build",
        "Builds",
        "Logs",
        "UserSettings",
        ".godot",
        "Intermediate",
        "Saved",
        "DerivedDataCache",
    }
)

_MAX_SCAN_FILES = 1500
_MAX_SCAN_DEPTH = 5
_MAX_DOC_BYTES = 6144
_MAX_AUDIO_SAMPLES = 12

_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|\d+|[가-힣]+")

_GENRE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "action_rpg": (
        "action",
        "rpg",
        "souls",
        "soulslike",
        "combat",
        "parry",
        "sword",
        "boss",
        "dungeon",
        "slash",
        "hack",
        "액션",
        "전투",
        "소울",
        "던전",
        "보스",
        "패링",
    ),
    "eastern_wuxia": (
        "wuxia",
        "samurai",
        "shinobi",
        "ninja",
        "katana",
        "xianxia",
        "martial",
        "guqin",
        "shamisen",
        "oriental",
        "eastern",
        "무협",
        "사극",
        "동양",
        "사무라이",
        "선협",
        "검객",
    ),
    "cozy_sim": (
        "cozy",
        "farm",
        "farming",
        "village",
        "town",
        "life",
        "sim",
        "casual",
        "harvest",
        "craft",
        "pet",
        "cooking",
        "garden",
        "힐링",
        "농장",
        "마을",
        "생활",
        "시뮬",
        "캐주얼",
        "요리",
    ),
    "retro_arcade": (
        "retro",
        "arcade",
        "platformer",
        "8bit",
        "16bit",
        "chiptune",
        "pixel",
        "roguelike",
        "roguelite",
        "bullet",
        "레트로",
        "아케이드",
        "플랫포머",
        "픽셀",
        "로그라이크",
    ),
    "horror_mystery": (
        "horror",
        "ghost",
        "haunted",
        "mystery",
        "thriller",
        "detective",
        "survival",
        "zombie",
        "darkness",
        "occult",
        "공포",
        "호러",
        "미스터리",
        "추리",
        "유령",
        "좀비",
    ),
    "scifi_action": (
        "scifi",
        "cyberpunk",
        "cyber",
        "space",
        "spaceship",
        "mecha",
        "robot",
        "laser",
        "plasma",
        "neon",
        "shooter",
        "fps",
        "우주",
        "사이버",
        "사이버펑크",
        "메카",
        "레이저",
        "슈터",
        "미래",
    ),
    "strategy_tactics": (
        "strategy",
        "tactics",
        "turnbased",
        "card",
        "deckbuilder",
        "tower",
        "defense",
        "chess",
        "전략",
        "전술",
        "턴제",
        "카드",
        "덱빌딩",
        "타워디펜스",
    ),
    "adventure_rpg": (
        "adventure",
        "fantasy",
        "quest",
        "hero",
        "kingdom",
        "magic",
        "explore",
        "모험",
        "판타지",
        "퀘스트",
        "탐험",
        "왕국",
    ),
}

_SETTING_KEYWORDS: dict[str, tuple[str, ...]] = {
    "eastern_historical": (
        "wuxia",
        "eastern",
        "oriental",
        "samurai",
        "katana",
        "bamboo",
        "temple",
        "dynasty",
        "guqin",
        "shamisen",
        "무협",
        "동양",
        "사극",
        "사무라이",
        "대나무",
        "고금",
    ),
    "dark_fantasy": (
        "dark",
        "souls",
        "crypt",
        "demon",
        "curse",
        "abyss",
        "dungeon",
        "blood",
        "gothic",
        "undead",
        "다크",
        "던전",
        "악마",
        "저주",
        "심연",
        "어둠",
    ),
    "cozy_pastoral": (
        "cozy",
        "village",
        "farm",
        "meadow",
        "forest",
        "tavern",
        "peaceful",
        "sunny",
        "garden",
        "마을",
        "평화",
        "숲",
        "농장",
        "힐링",
        "여관",
    ),
    "cyberpunk_scifi": (
        "scifi",
        "cyberpunk",
        "cyber",
        "neon",
        "space",
        "spaceship",
        "mecha",
        "orbital",
        "android",
        "laser",
        "우주",
        "사이버",
        "네온",
        "미래",
        "메카",
    ),
    "retro_8bit": (
        "retro",
        "8bit",
        "16bit",
        "pixel",
        "arcade",
        "chiptune",
        "nes",
        "snes",
        "레트로",
        "픽셀",
        "도트",
        "아케이드",
    ),
    "gothic_horror": (
        "horror",
        "ghost",
        "haunted",
        "asylum",
        "mansion",
        "nightmare",
        "occult",
        "공포",
        "유령",
        "저택",
        "악몽",
        "오컬트",
    ),
    "modern_tactical": (
        "modern",
        "tactical",
        "military",
        "rifle",
        "urban",
        "police",
        "stealth",
        "현대",
        "밀리터리",
        "전술",
        "총기",
    ),
    "high_fantasy": (
        "fantasy",
        "medieval",
        "castle",
        "knight",
        "dragon",
        "kingdom",
        "elf",
        "magic",
        "판타지",
        "중세",
        "기사",
        "성",
        "마법",
    ),
}

_ART_STYLE_KEYWORDS: dict[ArtStyle, tuple[str, ...]] = {
    "pixel_retro": (
        "pixel",
        "pixelart",
        "pixel-perfect",
        "8bit",
        "16bit",
        "dot",
        "tilemap",
        "chiptune",
        "픽셀",
        "도트",
        "레트로",
    ),
    "stylized_2d": (
        "2d",
        "sprite",
        "sprites",
        "handdrawn",
        "anime",
        "cartoon",
        "vector",
        "spine",
        "일러스트",
        "카툰",
        "애니",
    ),
    "realistic_3d": (
        "realistic",
        "photoreal",
        "hdrp",
        "pbr",
        "cinematic",
        "aaa",
        "ue5",
        "nanite",
        "실사",
        "시네마틱",
        "사실적",
    ),
    "stylized_3d": (
        "3d",
        "lowpoly",
        "urp",
        "stylized",
        "cel",
        "voxel",
        "로우폴리",
        "스타일라이즈",
    ),
    "minimal": (
        "minimal",
        "minimalist",
        "abstract",
        "puzzle",
        "ui",
        "미니멀",
        "추상",
        "퍼즐",
    ),
}

_PLATFORM_KEYWORDS: dict[TargetPlatform, tuple[str, ...]] = {
    "mobile": (
        "mobile",
        "android",
        "ios",
        "iphone",
        "ipad",
        "touch",
        "portrait",
        "모바일",
        "스마트폰",
        "안드로이드",
    ),
    "web": ("webgl", "html5", "browser", "phaser", "pixi", "canvas", "웹게임", "브라우저"),
    "pc_console": ("steam", "pc", "console", "playstation", "xbox", "switch", "스팀", "콘솔"),
}

_SETTING_BIBLE_TEMPLATES: dict[str, dict[str, Any]] = {
    "eastern_historical": {
        "tone_keywords": ["authentic", "dramatic", "organic", "resonant"],
        "materials_and_instruments": [
            "iron blade",
            "bamboo",
            "guqin",
            "shamisen",
            "flute",
            "taiko",
        ],
        "attack_and_reverb_notes": "Crisp metallic/wood onset with controlled medium natural room",
    },
    "dark_fantasy": {
        "tone_keywords": ["heavy", "gritty", "ominous", "grounded"],
        "materials_and_instruments": [
            "forged steel",
            "stone",
            "cello",
            "strings",
            "horn",
            "timpani",
        ],
        "attack_and_reverb_notes": "Weighty low-mid punch with restrained dark hall tail",
    },
    "cozy_pastoral": {
        "tone_keywords": ["warm", "gentle", "inviting", "acoustic"],
        "materials_and_instruments": [
            "wood",
            "acoustic_guitar",
            "harp",
            "flute",
            "kalimba",
            "piano",
        ],
        "attack_and_reverb_notes": "Soft rounded transients with intimate warm room ambience",
    },
    "cyberpunk_scifi": {
        "tone_keywords": ["sleek", "futuristic", "punchy", "atmospheric"],
        "materials_and_instruments": ["plasma", "servo metal", "sub_bass", "pad", "synth_lead"],
        "attack_and_reverb_notes": "Tight electronic transients with wide atmospheric stereo sheen",
    },
    "retro_8bit": {
        "tone_keywords": ["crisp", "energetic", "arcade", "playful"],
        "materials_and_instruments": ["chiptune", "sub_bass", "8-bit pulse", "snappy percussion"],
        "attack_and_reverb_notes": "Immediate zero-lag onset with very dry minimal reverb",
    },
    "gothic_horror": {
        "tone_keywords": ["eerie", "tense", "sparse", "unsettling"],
        "materials_and_instruments": [
            "creaking wood",
            "music_box",
            "celesta",
            "choir_pad",
            "pizzicato",
        ],
        "attack_and_reverb_notes": "Delicate eerie attack with long moody dark hall decay",
    },
    "modern_tactical": {
        "tone_keywords": ["tight", "realistic", "dry", "tactical"],
        "materials_and_instruments": ["steel", "concrete", "sub_bass", "tight drums", "synth_pad"],
        "attack_and_reverb_notes": (
            "Fast punchy transient, dry close-mic clarity for 3D spatial audio"
        ),
    },
    "high_fantasy": {
        "tone_keywords": ["heroic", "lush", "adventurous", "clear"],
        "materials_and_instruments": [
            "steel",
            "leather",
            "piano",
            "strings",
            "harp",
            "upright_bass",
        ],
        "attack_and_reverb_notes": "Balanced clean attack with warm concert hall presence",
    },
}


def _tokenize_identifier(text: str) -> list[str]:
    return [tok.lower() for tok in _CAMEL_SPLIT_RE.findall(text) if len(tok) >= 2]


def _score_bucket(
    token_counts: Counter[str],
    raw_text_lower: str,
    keyword_map: dict[str, tuple[str, ...]],
) -> list[tuple[str, float, list[str]]]:
    scored: list[tuple[str, float, list[str]]] = []
    for key, keywords in keyword_map.items():
        score = 0.0
        hits: list[str] = []
        for kw in keywords:
            if kw in token_counts:
                score += min(4.0, float(token_counts[kw]))
                hits.append(kw)
            elif len(kw) >= 3 and kw in raw_text_lower:
                score += 1.5
                hits.append(kw)
        if score > 0:
            scored.append((key, score, hits[:6]))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored


def _sample_existing_audio(audio_paths: list[Path]) -> AudioSampleSummary:
    if not audio_paths:
        return AudioSampleSummary()

    sample_rates: list[int] = []
    durations: list[float] = []
    lufs_vals: list[float] = []
    crest_vals: list[float] = []
    bright_ratios: list[float] = []

    for path in audio_paths[:_MAX_AUDIO_SAMPLES]:
        try:
            probe = probe_audio_metadata(path)
            samples, sr = decode_audio_samples(path, probe)
            if samples.size == 0:
                continue
            sample_rates.append(int(probe.sample_rate))
            durations.append(float(probe.duration_ms))
            lufs = measure_lufs_optional(samples, sr)
            if lufs is not None:
                lufs_vals.append(float(lufs))
            crest = measure_crest_factor_db(samples)
            if crest is not None:
                crest_vals.append(float(crest))
            bands = measure_band_energies_db(samples, sr)
            if "high" in bands and "low" in bands:
                bright_ratios.append(float(bands["high"]) - float(bands["low"]))
        except Exception:
            continue

    if not sample_rates:
        return AudioSampleSummary()

    common_sr = Counter(sample_rates).most_common(1)[0][0]
    return AudioSampleSummary(
        sampled_files=len(sample_rates),
        common_sample_rate=common_sr,
        avg_duration_ms=round(float(statistics.mean(durations)), 1),
        avg_lufs_i=round(float(statistics.mean(lufs_vals)), 2) if lufs_vals else None,
        avg_crest_factor_db=round(float(statistics.mean(crest_vals)), 2) if crest_vals else None,
        bright_ratio_db=round(float(statistics.mean(bright_ratios)), 2) if bright_ratios else None,
    )


def analyze_game_project(
    project_root: Path,
    *,
    bible: AudioBible | None = None,
    user_description: str = "",
    recent_prompts: list[str] | None = None,
    extra_docs: list[tuple[str, str]] | None = None,
    llm_http_client: Any | None = None,
) -> GameProfile:
    """Safely scan a game project directory and infer genre, setting, art style, and platform."""
    root = project_root.resolve()
    engine: EngineDetected = "unknown"
    evidence: list[str] = []
    token_counts: Counter[str] = Counter()
    text_chunks: list[str] = []
    audio_files: list[Path] = []

    # 1. Engine & project metadata detection
    if (root / "ProjectSettings" / "ProjectSettings.asset").is_file() or (root / "Assets").is_dir():
        engine = "unity"
        evidence.append("Unity 프로젝트 구조 감지 (Assets/ 또는 ProjectSettings/)")
        for meta_rel in ("ProjectSettings/ProjectSettings.asset", "Packages/manifest.json"):
            mp = root / meta_rel
            if mp.is_file():
                try:
                    snippet = mp.read_text(encoding="utf-8", errors="ignore")[:_MAX_DOC_BYTES]
                    text_chunks.append(snippet)
                    token_counts.update(_tokenize_identifier(snippet))
                except OSError:
                    pass
    elif (root / "project.godot").is_file():
        engine = "godot"
        evidence.append("Godot 프로젝트 감지 (project.godot)")
        try:
            snippet = (root / "project.godot").read_text(encoding="utf-8", errors="ignore")[
                :_MAX_DOC_BYTES
            ]
            text_chunks.append(snippet)
            token_counts.update(_tokenize_identifier(snippet))
        except OSError:
            pass
    elif any(root.glob("*.uproject")):
        engine = "unreal"
        evidence.append("Unreal Engine 프로젝트 감지 (*.uproject)")
        token_counts["realistic"] += 2
        token_counts["3d"] += 2
    elif (root / "package.json").is_file():
        try:
            pkg_txt = (root / "package.json").read_text(encoding="utf-8", errors="ignore")[
                :_MAX_DOC_BYTES
            ]
            low_pkg = pkg_txt.lower()
            if any(
                k in low_pkg for k in ("phaser", "pixi", "three", "babylon", "kaboom", "excalibur")
            ):
                engine = "web"
                evidence.append("웹 게임 엔진 패키지 감지 (package.json)")
            text_chunks.append(pkg_txt)
            token_counts.update(_tokenize_identifier(pkg_txt))
        except OSError:
            pass

    # 2. Safe bounded directory walk for docs, asset/script tokens, and existing audio
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        rel_parts = cur.relative_to(root).parts
        if len(rel_parts) >= _MAX_SCAN_DEPTH:
            dirnames[:] = []
        else:
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")]

        for part in rel_parts:
            token_counts.update(_tokenize_identifier(part))

        for fname in filenames:
            scanned += 1
            if scanned > _MAX_SCAN_FILES:
                break
            fpath = cur / fname
            ext = fpath.suffix.lower()
            token_counts.update(_tokenize_identifier(fpath.stem))

            if ext in (".md", ".txt") and len(rel_parts) <= 2:
                if fpath.name.lower().startswith(("readme", "gdd", "design", "prd", "game")):
                    try:
                        doc = fpath.read_text(encoding="utf-8", errors="ignore")[:_MAX_DOC_BYTES]
                        text_chunks.append(doc)
                        # Weight docs higher than stray filenames
                        for tok in _tokenize_identifier(doc):
                            token_counts[tok] += 2
                        evidence.append(f"문서 분석: {fpath.relative_to(root).as_posix()}")
                    except OSError:
                        pass
            elif ext in (".wav", ".ogg", ".mp3", ".flac") and len(audio_files) < _MAX_AUDIO_SAMPLES:
                audio_files.append(fpath)

        if scanned > _MAX_SCAN_FILES:
            break

    # 3. Incorporate existing AudioBible, user description, and recent prompts (high weight)
    if bible is not None:
        bible_text = " ".join(
            [
                bible.project_name,
                bible.genre,
                *bible.tone_keywords,
                *bible.materials_and_instruments,
                bible.attack_and_reverb_notes,
            ]
        )
        text_chunks.append(bible_text)
        for tok in _tokenize_identifier(bible_text):
            token_counts[tok] += 3

    if user_description.strip():
        text_chunks.append(user_description)
        for tok in _tokenize_identifier(user_description):
            token_counts[tok] += 4
        evidence.append("사용자 게임 설명 반영")

    if recent_prompts:
        joined = " ".join(recent_prompts[:20])
        text_chunks.append(joined)
        for tok in _tokenize_identifier(joined):
            token_counts[tok] += 2

    analyzed_doc_names: list[str] = []
    if extra_docs:
        for fname, doc_text in extra_docs:
            analyzed_doc_names.append(fname)
            snippet = doc_text[:_MAX_DOC_BYTES * 2]
            text_chunks.append(snippet)
            for tok in _tokenize_identifier(snippet):
                token_counts[tok] += 3
            evidence.append(f"업로드 기획서 분석: {fname} ({len(doc_text):,}자)")

    raw_text_lower = "\n".join(text_chunks).lower()

    # 4. Classify primary genre, setting, art style, and platform
    genre_scores = _score_bucket(token_counts, raw_text_lower, _GENRE_KEYWORDS)
    setting_scores = _score_bucket(token_counts, raw_text_lower, _SETTING_KEYWORDS)
    art_scores = _score_bucket(token_counts, raw_text_lower, _ART_STYLE_KEYWORDS)
    platform_scores = _score_bucket(token_counts, raw_text_lower, _PLATFORM_KEYWORDS)

    if genre_scores:
        primary_genre = genre_scores[0][0]
        sub_genres = [item[0] for item in genre_scores[1:3] if item[1] >= 2.0]
        evidence.append(f"장르 추론 ({primary_genre}): {', '.join(genre_scores[0][2])}")
    else:
        primary_genre = "adventure_rpg"
        sub_genres = []

    if setting_scores:
        setting_era = setting_scores[0][0]
        evidence.append(f"세계관/시대 추론 ({setting_era}): {', '.join(setting_scores[0][2])}")
    else:
        # Sensible default setting aligned with primary_genre
        genre_to_setting = {
            "eastern_wuxia": "eastern_historical",
            "cozy_sim": "cozy_pastoral",
            "retro_arcade": "retro_8bit",
            "horror_mystery": "gothic_horror",
            "scifi_action": "cyberpunk_scifi",
            "action_rpg": "dark_fantasy",
        }
        setting_era = genre_to_setting.get(primary_genre, "high_fantasy")

    if art_scores:
        art_style: ArtStyle = art_scores[0][0]  # type: ignore[assignment]
        evidence.append(f"아트 스타일 추론 ({art_style}): {', '.join(art_scores[0][2])}")
    elif setting_era == "retro_8bit" or primary_genre == "retro_arcade":
        art_style = "pixel_retro"
    elif engine == "unreal":
        art_style = "realistic_3d"
    else:
        art_style = "stylized_3d"

    if platform_scores:
        target_platform: TargetPlatform = platform_scores[0][0]  # type: ignore[assignment]
        evidence.append(f"타겟 플랫폼 추론 ({target_platform}): {', '.join(platform_scores[0][2])}")
    elif engine == "web":
        target_platform = "web"
    else:
        target_platform = "pc_console"

    # 5. Sample existing project audio for baseline acoustic characteristics
    audio_summary = _sample_existing_audio(audio_files)
    if audio_summary.sampled_files > 0:
        evidence.append(
            f"기존 오디오 {audio_summary.sampled_files}개 표본 분석 "
            f"(기준 {audio_summary.common_sample_rate}Hz)"
        )

    # Confidence reflects how much real signal we observed
    top_signal = (
        (genre_scores[0][1] if genre_scores else 0.0)
        + (setting_scores[0][1] if setting_scores else 0.0)
        + (art_scores[0][1] if art_scores else 0.0)
    )
    confidence = round(min(0.95, 0.35 + (top_signal / (top_signal + 8.0)) * 0.60), 3)

    # Build suggested AudioBible draft
    tpl = _SETTING_BIBLE_TEMPLATES.get(setting_era, _SETTING_BIBLE_TEMPLATES["high_fantasy"])
    pretty_genre = f"{primary_genre.replace('_', ' ').title()} ({setting_era.replace('_', ' ')})"
    default_preset = "sfx_2d_ui" if art_style in ("pixel_retro", "minimal") else "unity_3d_sfx"
    suggested_bible: dict[str, Any] = {
        "genre": pretty_genre,
        "tone_keywords": list(tpl["tone_keywords"]),
        "materials_and_instruments": list(tpl["materials_and_instruments"]),
        "attack_and_reverb_notes": str(tpl["attack_and_reverb_notes"]),
        "default_preset": default_preset,
    }
    mood_summary_ko = ""
    analysis_backend = "local_heuristic"

    # Deep Gemini Audio Director analysis when GDD documents are uploaded (or mock LLM injected)
    if extra_docs or llm_http_client is not None:
        llm_res = analyze_gdd_with_gemini(
            extra_docs or [],
            user_description=user_description,
            http_client=llm_http_client,
        )
        if llm_res:
            analysis_backend = "gemini"
            if llm_res.get("primary_genre"):
                primary_genre = str(llm_res["primary_genre"])
            if llm_res.get("sub_genres"):
                sub_genres = list(llm_res["sub_genres"])
            if llm_res.get("setting_era"):
                setting_era = str(llm_res["setting_era"])
            if llm_res.get("art_style"):
                art_style = llm_res["art_style"]
            if llm_res.get("target_platform"):
                target_platform = llm_res["target_platform"]
            if llm_res.get("mood_summary_ko"):
                mood_summary_ko = str(llm_res["mood_summary_ko"])

            pretty_genre = (
                f"{primary_genre.replace('_', ' ').title()} ({setting_era.replace('_', ' ')})"
            )
            default_preset = (
                "sfx_2d_ui" if art_style in ("pixel_retro", "minimal") else "unity_3d_sfx"
            )
            suggested_bible["genre"] = pretty_genre
            suggested_bible["default_preset"] = default_preset
            if llm_res.get("tone_keywords"):
                suggested_bible["tone_keywords"] = list(llm_res["tone_keywords"])
            if llm_res.get("materials_and_instruments"):
                suggested_bible["materials_and_instruments"] = list(
                    llm_res["materials_and_instruments"]
                )
            if llm_res.get("attack_and_reverb_notes"):
                suggested_bible["attack_and_reverb_notes"] = str(
                    llm_res["attack_and_reverb_notes"]
                )
            if llm_res.get("evidence"):
                evidence = [*list(llm_res["evidence"]), *evidence]
            confidence = max(confidence, 0.88)

    if not mood_summary_ko:
        tone_preview = ", ".join(suggested_bible["tone_keywords"][:4])
        mood_summary_ko = (
            f"{pretty_genre} · {art_style.replace('_', ' ')}({target_platform}) 기준의 "
            f"{tone_preview} 사운드 톤으로 분석되었습니다."
        )

    style_bucket_key = f"{primary_genre}:{setting_era}:{art_style}"
    return GameProfile(
        schema_version=1,
        engine_detected=engine,
        primary_genre=primary_genre,
        sub_genres=sub_genres,
        setting_era=setting_era,
        art_style=art_style,
        target_platform=target_platform,
        style_bucket_key=style_bucket_key,
        confidence=confidence,
        mood_summary_ko=mood_summary_ko,
        analyzed_docs=analyzed_doc_names,
        analysis_backend=analysis_backend,
        evidence=evidence[:12],
        audio_sample_summary=audio_summary,
        suggested_audio_bible=suggested_bible,
        confirmed_by_user=False,
        updated_at=utc_now_iso(),
    )
