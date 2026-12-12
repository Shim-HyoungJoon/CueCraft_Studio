"""Zero-cost-first Korean -> English sound-design prompt translator.

Translation priority chain (never raises; always falls back cleanly):
  1. English input -> pass through verbatim (0 API calls)
  2. GEMINI_API_KEY (Google AI Studio free tier, 0 KRW) -> gemini-2.5-flash-lite
  3. OLLAMA_URL (local 0 KRW LLM) -> qwen2.5:3b (configurable)
  4. OPENAI_API_KEY -> gpt-4o-mini (or OpenAI-compatible endpoint)
  5. Built-in expanded Korean sound-design & material dictionary (0 KRW, offline)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import httpx

from soundforge.core.env import load_dotenv_file

Modality = Literal["sfx", "bgm", "ambience"]

_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_TRANSLATION_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_DISK_CACHE_MAX_ITEMS = 500


def _disk_cache_path() -> Path:
    base = os.environ.get("SOUNDFORGE_HOME", "").strip()
    root = Path(base) if base else (Path.home() / ".soundforge")
    return root / "llm_translation_cache.json"


def _disk_cache_key(prompt: str, scope: str) -> str:
    return hashlib.sha256(f"{scope}::{prompt}".encode()).hexdigest()[:24]


def _load_disk_cache_entry(key: str) -> dict[str, Any] | None:
    path = _disk_cache_path()
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        val = data.get(key) if isinstance(data, dict) else None
        return dict(val) if isinstance(val, dict) else None
    except Exception:
        return None


def _save_disk_cache_entries(entries: dict[str, dict[str, Any]]) -> None:
    if not entries:
        return
    path = _disk_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, Any] = {}
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                existing = raw
        existing.update(entries)
        if len(existing) > _DISK_CACHE_MAX_ITEMS:
            keys_to_keep = list(existing.keys())[-_DISK_CACHE_MAX_ITEMS:]
            existing = {k: existing[k] for k in keys_to_keep}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass

_SFX_SYSTEM_PROMPT = (
    "You are a veteran game sound designer translating Korean audio requests into vivid, "
    "concrete English prompts for Stable Audio Open Small (SFX/Ambience). "
    "Return ONLY valid JSON with keys: "
    '"prompt_en" (vivid English sound design description specifying material, acoustic action, '
    "attack transient, body, and tail/reverb; end SFX with 'game sfx' and ambience with "
    "'seamless ambience loop'), "
    '"set_slug" (short lowercase ASCII snake_case 2-4 words, e.g. water_drop_click), '
    '"modality" ("sfx" | "bgm" | "ambience"), '
    '"duration_sec" (number: 0.4-1.0 for UI clicks, 1.0-3.0 for action SFX, 8-10 for ambience). '
    "Preserve every material/texture metaphor faithfully (e.g. water droplet, wood knock, "
    "glass chime)."
)

_BGM_SYSTEM_PROMPT = (
    "You are an AAA game music composer and mastering producer crafting high-fidelity English "
    "music captions for ACE-Step 1.5 XL-SFT. "
    "Translate the Korean request into a rich, natural, comma-separated musical caption — "
    "NEVER use SFX jargon like 'attack transient', 'dry tail', or 'game sfx'. "
    "Return ONLY valid JSON with keys: "
    '"prompt_en" (comma-separated musical caption structured as: '
    "[genre & sub-genre], [mood & emotional arc], "
    "[3-5 specific rich acoustic/electronic instruments with playing articulation, e.g. "
    "lush orchestral strings legato, solo cello, warm grand piano, brass swells, taiko drums], "
    "[studio mix & production cues: studio master quality, wide stereo soundstage, "
    "crisp instrument separation, balanced warm low-end, natural hall acoustics, "
    "clean dynamic range, instrumental]), "
    '"set_slug" (short lowercase ASCII snake_case 2-4 words, e.g. epic_boss_orchestra), '
    '"modality" ("bgm"), '
    '"duration_sec" (number between 32 and 60, typically 36-48 for full musical phrasing), '
    '"bpm" (optional integer tempo 60-180 matching the scene energy).'
)

# Backwards-compatible alias
_SYSTEM_PROMPT = _SFX_SYSTEM_PROMPT

# Ordered longest/most-specific phrases first per domain, materials & actions before adjectives
_KO_SOUND_DICT: tuple[tuple[str, str, str], ...] = (
    # Liquids / Water / Bubbles
    ("물방울", "water droplet liquid plop, resonant bubble pop", "water_drop"),
    ("방울", "delicate droplet pop", "droplet"),
    ("뽀글", "bubbly liquid pop", "bubble"),
    ("거품", "bubbly fizz pop", "bubble"),
    ("물보라", "water splash spray", "water_splash"),
    ("물결", "gentle water ripple", "water_ripple"),
    ("빗소리", "gentle steady rain ambience", "rain_ambience"),
    ("물", "liquid water splash", "water"),
    # Glass / Crystal / Ice / Wood / Stone / Metal / Cloth / Paper
    ("유리구슬", "clear glass marble clink", "glass_marble"),
    ("크리스탈", "bright crystalline shimmer chime", "crystal"),
    ("수정", "bright crystalline chime", "crystal"),
    ("유리", "crisp glass clink", "glass"),
    ("얼음", "crisp frosty ice crackle", "ice"),
    ("나무", "warm hollow wooden knock tap", "wood"),
    ("목재", "warm wooden knock", "wood"),
    ("철검", "heavy iron sword", "iron_sword"),
    ("금속", "resonant metallic ring", "metal"),
    ("쇠", "heavy metallic clang", "metal"),
    ("종이", "crisp paper page rustle", "paper"),
    ("책", "book page turn rustle", "book"),
    ("가죽", "soft muffled leather thud", "leather"),
    ("돌", "solid stone rock impact", "stone"),
    ("바위", "heavy boulder rock crash", "rock"),
    ("모래", "gritty sand crunch", "sand"),
    ("자갈", "gravel crunch", "gravel"),
    ("눈밭", "crisp snow crunch", "snow"),
    # Elements & Magic
    ("화염", "roaring fire flame whoosh", "fire"),
    ("불꽃", "crackling flame burst", "flame"),
    ("불", "warm fire crackle whoosh", "fire"),
    ("번개", "sharp electric lightning crack", "lightning"),
    ("전기", "crackling electric zap", "electric"),
    ("레이저", "crisp sci-fi laser zap", "laser"),
    ("마법", "sparkling magical spell cast", "magic_spell"),
    ("스킬", "energetic fantasy skill cast", "skill"),
    ("회복", "warm shimmering healing chime", "heal"),
    ("힐", "warm shimmering healing chime", "heal"),
    ("포탈", "swirling dimensional portal whoosh", "portal"),
    # Combat / Action / Impact
    ("패링", "sharp metallic parry clash", "parry"),
    ("베기", "fast sharp blade slash whoosh", "slash"),
    ("검", "metallic sword blade", "sword"),
    ("칼", "sharp blade", "blade"),
    ("화살", "taut bowstring twang arrow whoosh", "arrow"),
    ("활", "wooden bowstring release", "bow"),
    ("방패", "heavy shield block thud", "shield"),
    ("타격", "punchy crisp impact hit", "impact"),
    ("충격", "heavy impact thump", "impact"),
    ("폭발", "deep cinematic explosion boom", "explosion"),
    ("총소리", "punchy crisp gunshot", "gunshot"),
    ("총", "crisp gunshot", "gunshot"),
    ("발소리", "grounded footsteps", "footsteps"),
    ("발걸음", "natural footsteps", "footsteps"),
    ("점프", "light bouncy jump whoosh", "jump"),
    ("대시", "fast airy dash whoosh", "dash"),
    ("바람", "airy wind whoosh", "wind"),
    ("문", "heavy wooden door creak", "door"),
    # Creatures & Cute/Cartoon
    ("슬라임", "squishy bouncy jelly slime pop", "slime"),
    ("젤리", "soft bouncy jelly wobble pop", "jelly"),
    ("몬스터", "deep creature growl", "monster"),
    ("포효", "powerful beast roar", "roar"),
    ("고양이", "cute soft cat meow", "cat"),
    ("새소리", "peaceful forest birds chirping", "birds"),
    # UI / Menu / Rewards
    ("메뉴", "clean ui menu", "ui_menu"),
    ("버튼", "tactile ui button", "ui_button"),
    ("클릭", "crisp short click", "click"),
    ("선택", "clean ui select", "select"),
    ("확인", "positive ui confirm", "confirm"),
    ("취소", "soft downward ui cancel", "cancel"),
    ("알림", "bright notification chime", "notify"),
    ("코인", "bright metallic coin pickup chime", "coin_pickup"),
    ("보상", "sparkling reward fanfare chime", "reward"),
    ("레벨업", "uplifting level up chime fanfare", "level_up"),
    ("오류", "short muted error buzz", "error"),
    ("경고", "clear alert warning tone", "warning"),
    # BGM / Scenes / Genres / Musical Instruments
    ("보스전", "intense dramatic epic boss battle soundtrack", "boss_battle"),
    ("보스", "dramatic intense boss battle", "boss"),
    ("전투", "energetic cinematic action combat", "combat"),
    ("결전", "climactic heroic final battle", "final_battle"),
    ("마을", "cozy peaceful pastoral village theme", "village"),
    ("여관", "warm cozy acoustic medieval tavern theme", "tavern"),
    ("로비", "welcoming atmospheric game lobby theme", "lobby"),
    ("필드", "adventurous sweeping exploration field theme", "field"),
    ("던전", "dark mysterious brooding dungeon soundtrack", "dungeon"),
    ("동굴", "echoing dark subterranean cave atmosphere", "cave"),
    ("타이틀", "memorable cinematic epic main title theme", "title_theme"),
    ("엔딩", "emotional nostalgic cinematic ending theme", "ending_theme"),
    ("승리", "triumphant uplifting victory fanfare theme", "victory"),
    ("무협", "eastern wuxia martial arts traditional", "wuxia"),
    ("국악", "korean traditional gugak instruments, gayageum, daegeum flute", "gugak"),
    ("동양", "eastern traditional instruments, guqin, bamboo flute, taiko", "eastern"),
    ("대금", "expressive bamboo daegeum flute", "daegeum"),
    ("가야금", "resonant plucked gayageum zither", "gayageum"),
    ("판타지", "epic fantasy orchestral", "fantasy"),
    ("시네마틱", "cinematic film score orchestral", "cinematic"),
    (
        "오케스트라",
        "rich symphonic orchestral strings, warm brass, timpani percussion",
        "orchestra",
    ),
    ("바이올린", "expressive solo violin and legato string ensemble", "violin"),
    ("첼로", "deep expressive solo cello", "cello"),
    ("플루트", "airy lyrical concert flute", "flute"),
    ("하프", "shimmering arpeggiated concert harp", "harp"),
    ("합창", "ethereal epic choral choir pad", "choir"),
    ("피아노", "expressive warm concert grand piano", "piano"),
    ("기타", "warm fingerpicked acoustic guitar", "guitar"),
    ("일렉기타", "driven electric guitar riffs", "electric_guitar"),
    ("재즈", "smooth sophisticated acoustic jazz ensemble, upright bass, brushed drums", "jazz"),
    (
        "로파이",
        "warm chill lo-fi hip hop beats, mellow electric piano, gentle vinyl warmth",
        "lofi",
    ),
    ("신스웨이브", "retro analog synthwave, lush Juno pads, punchy gated drums", "synthwave"),
    ("일렉트로닉", "modern polished electronic production, crisp punchy synth bass", "electronic"),
    ("어쿠스틱", "warm intimate acoustic ensemble", "acoustic"),
    ("메탈", "heavy tight symphonic metal guitar and driving drums", "metal"),
    ("록", "energetic driving rock band arrangement", "rock"),
    ("레트로", "retro 8-bit chiptune arcade", "retro"),
    ("픽셀", "retro pixel arcade", "pixel"),
    (
        "사이버펑크",
        "cyberpunk neon analog synth, deep sub bass, futuristic percussion",
        "cyberpunk",
    ),
    ("우주", "sci-fi cosmic ambient space synth, lush atmospheric pads", "scifi"),
    ("공포", "eerie dark horror suspense, dissonant strings, eerie ambience", "horror"),
    ("숲속", "calm forest nature ambience", "forest"),
    ("숲", "calm forest nature ambience", "forest"),
    ("파도", "gentle ocean waves ambience", "ocean"),
    ("모닥불", "warm crackling campfire ambience", "campfire"),
    ("환경음", "seamless natural ambience loop", "ambience"),
    ("배경음악", "instrumental game soundtrack", "bgm"),
    ("배경음", "instrumental game soundtrack", "bgm"),
    ("브금", "instrumental game soundtrack", "bgm"),
    # Adjectives / Acoustic Envelope Modifiers (kept last so nouns name the slug)
    ("청량한", "refreshing bright crystal clear", ""),
    ("맑은", "clear pure bell-like", ""),
    ("경쾌한", "light snappy upbeat", ""),
    ("신나는", "exciting energetic uplifting", ""),
    ("긴박한", "urgent fast-paced high-stakes", ""),
    ("비장한", "heroic solemn tragic grandeur", ""),
    ("서정적인", "lyrical emotional heartfelt melodic", ""),
    ("몽환적인", "dreamy ethereal atmospheric shimmering", ""),
    ("쫀득한", "elastic bouncy resonant", ""),
    ("귀여운", "cute bright playful", ""),
    ("긴장감", "tense suspenseful urgent", ""),
    ("웅장한", "epic grand cinematic sweeping", ""),
    ("어두운", "dark moody brooding", ""),
    ("평화로운", "peaceful gentle serene calm", ""),
    ("묵직한", "heavy deep punchy weight", ""),
    ("날카로운", "sharp crisp transient", ""),
    ("부드러운", "warm soft smooth", ""),
    ("짧", "short dry tail", ""),
    ("잔향", "controlled reverb tail", ""),
)


def _clean_slug(raw: str, fallback: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", (raw or "").lower())
    dedup: list[str] = []
    for tok in tokens:
        if tok not in dedup:
            dedup.append(tok)
        if len(dedup) >= 4:
            break
    return "_".join(dedup)[:36] if dedup else fallback


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None


def _select_system_prompt(modality_hint: Modality | None, default_modality: Modality) -> str:
    eff = modality_hint or default_modality
    return _BGM_SYSTEM_PROMPT if eff == "bgm" else _SFX_SYSTEM_PROMPT


def _translate_via_gemini(
    prompt: str,
    *,
    api_key: str,
    modality_hint: Modality | None,
    default_modality: Modality = "sfx",
    http_client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    configured = os.environ.get("SOUNDFORGE_GEMINI_MODEL", "").strip()
    candidate_models = (
        [configured] if configured else ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
    )
    sys_prompt = _select_system_prompt(modality_hint, default_modality)
    user_msg = f"Korean request: {prompt}"
    if modality_hint:
        user_msg += f"\nPreferred modality: {modality_hint}"
    body = {
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json",
            "maxOutputTokens": 400,
        },
    }
    try:
        for model in candidate_models:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                f"?key={api_key}"
            )
            if http_client is not None:
                resp = http_client.post(url, json=body, timeout=10.0)
            else:
                with httpx.Client() as client:
                    resp = client.post(url, json=body, timeout=10.0)
            if resp.status_code == 404:
                continue
            if resp.status_code != 200:
                return None
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return _extract_json_object(str(text))
        return None
    except Exception:
        return None


def _translate_via_ollama(
    prompt: str,
    *,
    ollama_url: str,
    modality_hint: Modality | None,
    default_modality: Modality = "sfx",
    http_client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    model = os.environ.get("SOUNDFORGE_OLLAMA_MODEL", "qwen2.5:3b").strip()
    url = f"{ollama_url.rstrip('/')}/api/chat"
    sys_prompt = _select_system_prompt(modality_hint, default_modality)
    user_msg = f"Korean request: {prompt}"
    if modality_hint:
        user_msg += f"\nPreferred modality: {modality_hint}"
    body = {
        "model": model,
        "format": "json",
        "stream": False,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
    }
    try:
        if http_client is not None:
            resp = http_client.post(url, json=body, timeout=12.0)
        else:
            with httpx.Client() as client:
                resp = client.post(url, json=body, timeout=12.0)
        if resp.status_code != 200:
            return None
        text = resp.json().get("message", {}).get("content", "")
        return _extract_json_object(str(text))
    except Exception:
        return None


def _translate_via_openai(
    prompt: str,
    *,
    api_key: str,
    modality_hint: Modality | None,
    default_modality: Modality = "sfx",
    http_client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    base = os.environ.get("SOUNDFORGE_OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("SOUNDFORGE_OPENAI_MODEL", "gpt-4o-mini").strip()
    url = f"{base}/chat/completions"
    sys_prompt = _select_system_prompt(modality_hint, default_modality)
    user_msg = f"Korean request: {prompt}"
    if modality_hint:
        user_msg += f"\nPreferred modality: {modality_hint}"
    body = {
        "model": model,
        "temperature": 0.25,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        if http_client is not None:
            resp = http_client.post(url, json=body, headers=headers, timeout=8.0)
        else:
            with httpx.Client() as client:
                resp = client.post(url, json=body, headers=headers, timeout=8.0)
        if resp.status_code != 200:
            return None
        text = resp.json()["choices"][0]["message"]["content"]
        return _extract_json_object(str(text))
    except Exception:
        return None


def translate_korean_with_dictionary(
    prompt: str,
    *,
    modality: Modality,
) -> tuple[str, str]:
    """Offline zero-cost Korean -> English sound-design translation with rich material coverage."""
    raw = (prompt or "").strip()
    if not _HANGUL_RE.search(raw):
        slug = _clean_slug(raw, "bgm_track" if modality == "bgm" else "game_sfx")
        return raw, slug

    en_parts: list[str] = []
    slug_parts: list[str] = []

    mixed_en = re.findall(r"[A-Za-z][A-Za-z0-9_-]{1,20}", raw)
    for tok in mixed_en:
        low_tok = tok.lower()
        if low_tok not in ("sfx", "bgm"):
            en_parts.append(low_tok)
            if len(slug_parts) < 2:
                slug_parts.append(low_tok)

    remaining = raw
    for ko, en, slug_tok in _KO_SOUND_DICT:
        if ko in remaining:
            remaining = remaining.replace(ko, " ")
            if en not in en_parts:
                en_parts.append(en)
            if slug_tok:
                for sub_tok in slug_tok.split("_"):
                    if sub_tok and sub_tok not in slug_parts and len(slug_parts) < 4:
                        slug_parts.append(sub_tok)

    if not en_parts:
        if modality == "bgm":
            en_parts.append("expressive cinematic game soundtrack")
        elif modality == "ambience":
            en_parts.append("natural game atmosphere")
        else:
            en_parts.append("crisp game sound effect")

    if modality == "bgm":
        suffix = (
            "studio master quality, wide stereo soundstage, clean instrument separation, "
            "balanced warm dynamics, instrumental"
        )
    elif modality == "ambience":
        suffix = "seamless ambience loop"
    else:
        suffix = "game sfx"
    enriched = ", ".join(en_parts)
    if suffix not in enriched.lower():
        enriched = f"{enriched}, {suffix}"

    slug = (
        "_".join(slug_parts)[:36]
        if slug_parts
        else ("bgm_track" if modality == "bgm" else "game_sfx")
    )
    return enriched, slug


def translate_sound_prompt(
    prompt: str,
    *,
    default_modality: Modality,
    modality_override: Modality | None = None,
    llm_http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Translate Korean sound descriptions into vivid English for AI audio models.

    Uses optional zero-cost Gemini API / Ollama / OpenAI when configured in `.env`,
    and always falls back cleanly to the expanded offline sound-design dictionary.
    """
    raw = (prompt or "").strip()
    eff_mod: Modality = modality_override or default_modality
    if not _HANGUL_RE.search(raw):
        return {
            "prompt_en": raw,
            "set_slug": _clean_slug(raw, "bgm_track" if eff_mod == "bgm" else "game_sfx"),
            "modality": eff_mod,
            "suggested_duration_sec": None,
            "suggested_bpm": None,
            "translator_backend": "passthrough",
        }

    load_dotenv_file()
    gemini_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    ollama_url = os.environ.get("OLLAMA_URL", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    preferred_backend = (
        "gemini"
        if gemini_key
        else ("ollama" if ollama_url else ("openai" if openai_key else "local_dict"))
    )
    cache_scope = f"{eff_mod}:{modality_override or ''}:{preferred_backend}"
    cache_key = (raw, cache_scope)
    if llm_http_client is None:
        if cache_key in _TRANSLATION_CACHE:
            return dict(_TRANSLATION_CACHE[cache_key])
        disk_hit = _load_disk_cache_entry(_disk_cache_key(raw, cache_scope))
        if disk_hit is not None:
            _TRANSLATION_CACHE[cache_key] = dict(disk_hit)
            return dict(disk_hit)

    llm_data: dict[str, Any] | None = None
    backend = "local_dict"

    if gemini_key:
        llm_data = _translate_via_gemini(
            raw,
            api_key=gemini_key,
            modality_hint=modality_override,
            default_modality=eff_mod,
            http_client=llm_http_client,
        )
        if llm_data is not None:
            backend = "gemini"
    elif ollama_url:
        llm_data = _translate_via_ollama(
            raw,
            ollama_url=ollama_url,
            modality_hint=modality_override,
            default_modality=eff_mod,
            http_client=llm_http_client,
        )
        if llm_data is not None:
            backend = "ollama"
    elif openai_key:
        llm_data = _translate_via_openai(
            raw,
            api_key=openai_key,
            modality_hint=modality_override,
            default_modality=eff_mod,
            http_client=llm_http_client,
        )
        if llm_data is not None:
            backend = "openai"

    if llm_data and str(llm_data.get("prompt_en") or "").strip():
        prompt_en = str(llm_data["prompt_en"]).strip()
        raw_mod = str(llm_data.get("modality") or "").strip().lower()
        chosen_mod: Modality = (
            modality_override
            if modality_override is not None
            else (raw_mod if raw_mod in ("sfx", "bgm", "ambience") else eff_mod)  # type: ignore[assignment]
        )
        slug = _clean_slug(
            str(llm_data.get("set_slug") or prompt_en),
            "bgm_track" if chosen_mod == "bgm" else "game_sfx",
        )
        sug_dur: float | None = None
        try:
            raw_dur = (
                llm_data.get("duration_sec")
                if llm_data.get("duration_sec") is not None
                else llm_data.get("suggested_duration_sec")
            )
            if raw_dur is not None:
                val = float(raw_dur)
                if 0.3 <= val <= 180.0:
                    sug_dur = round(val, 2)
        except (TypeError, ValueError):
            sug_dur = None
        sug_bpm: int | None = None
        try:
            raw_bpm = (
                llm_data.get("bpm")
                if llm_data.get("bpm") is not None
                else llm_data.get("suggested_bpm")
            )
            if raw_bpm is not None:
                bval = int(round(float(raw_bpm)))
                if 40 <= bval <= 240:
                    sug_bpm = bval
        except (TypeError, ValueError):
            sug_bpm = None
        result = {
            "prompt_en": prompt_en,
            "set_slug": slug,
            "modality": chosen_mod,
            "suggested_duration_sec": sug_dur,
            "suggested_bpm": sug_bpm,
            "translator_backend": backend,
        }
    else:
        prompt_en, slug = translate_korean_with_dictionary(raw, modality=eff_mod)
        result = {
            "prompt_en": prompt_en,
            "set_slug": slug,
            "modality": eff_mod,
            "suggested_duration_sec": None,
            "suggested_bpm": None,
            "translator_backend": "local_dict",
        }

    if llm_http_client is None:
        _TRANSLATION_CACHE[cache_key] = dict(result)
        if result["translator_backend"] in ("gemini", "ollama", "openai"):
            _save_disk_cache_entries({_disk_cache_key(raw, cache_scope): dict(result)})
    return result


_BATCH_TRANSLATE_PROMPT = (
    "You are a veteran game audio director translating a JSON array of Korean audio requests "
    "into high-craft English prompts for Stable Audio (SFX/Ambience) or ACE-Step 1.5 XL-SFT (BGM). "
    "Return ONLY a JSON object with key \"items\" containing an array of the exact same length "
    "and order as input. Each object MUST have: "
    '"prompt_en" (vivid English sound design prompt for SFX/ambience, or natural comma-separated '
    "studio music caption with instruments & wide stereo mix cues for BGM), "
    '"set_slug" (short lowercase ASCII snake_case 2-4 words), '
    '"modality" ("sfx" | "bgm" | "ambience"), '
    '"duration_sec" (number), and optional "bpm" (integer 40-240 for BGM or null).'
)


def translate_sound_prompts_batch(
    items: list[tuple[str, Modality, Modality | None]],
    *,
    llm_http_client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Batch-translate Korean prompts in a single Gemini JSON call to cut input tokens ~75%.

    Each tuple is `(prompt, default_modality, modality_override)`. Populates both memory and
    persistent disk caches so subsequent single calls hit cache at zero token cost.
    """
    if not items:
        return []
    load_dotenv_file()
    gemini_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )

    results: list[dict[str, Any] | None] = [None] * len(items)
    pending_indices: list[int] = []
    pending_payload: list[dict[str, Any]] = []

    for idx, (prompt, def_mod, mod_ov) in enumerate(items):
        raw = (prompt or "").strip()
        eff_mod: Modality = mod_ov or def_mod
        if not raw or not _HANGUL_RE.search(raw):
            results[idx] = translate_sound_prompt(
                raw,
                default_modality=def_mod,
                modality_override=mod_ov,
                llm_http_client=llm_http_client,
            )
            continue
        scope = f"{eff_mod}:{mod_ov or ''}:gemini"
        ck = (raw, scope)
        if llm_http_client is None:
            cached = _TRANSLATION_CACHE.get(ck) or _load_disk_cache_entry(
                _disk_cache_key(raw, scope)
            )
            if cached is not None:
                _TRANSLATION_CACHE[ck] = dict(cached)
                results[idx] = dict(cached)
                continue
        if gemini_key:
            pending_indices.append(idx)
            pending_payload.append(
                {
                    "index": len(pending_payload),
                    "korean": raw,
                    "preferred_modality": mod_ov or def_mod,
                }
            )

    if gemini_key and len(pending_payload) >= 2:
        configured = os.environ.get("SOUNDFORGE_GEMINI_MODEL", "").strip()
        candidate_models = (
            [configured] if configured else ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
        )
        body = {
            "systemInstruction": {"parts": [{"text": _BATCH_TRANSLATE_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": json.dumps(pending_payload, ensure_ascii=False)}],
                }
            ],
            "generationConfig": {
                "temperature": 0.25,
                "responseMimeType": "application/json",
                "maxOutputTokens": min(2400, 260 * len(pending_payload)),
            },
        }
        batch_items: list[dict[str, Any]] | None = None
        try:
            for model in candidate_models:
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
                    f":generateContent?key={gemini_key}"
                )
                if llm_http_client is not None:
                    resp = llm_http_client.post(url, json=body, timeout=18.0)
                else:
                    with httpx.Client() as client:
                        resp = client.post(url, json=body, timeout=18.0)
                if resp.status_code == 404:
                    continue
                if resp.status_code != 200:
                    break
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                parsed = _extract_json_object(str(text))
                if parsed and isinstance(parsed.get("items"), list):
                    batch_items = [x for x in parsed["items"] if isinstance(x, dict)]
                    break
        except Exception:
            batch_items = None

        if batch_items and len(batch_items) == len(pending_indices):
            disk_updates: dict[str, dict[str, Any]] = {}
            for orig_idx, row in zip(pending_indices, batch_items, strict=True):
                raw_p, def_mod, mod_ov = items[orig_idx]
                eff_mod = mod_ov or def_mod
                p_en = str(row.get("prompt_en") or "").strip()
                if not p_en:
                    continue
                raw_mod = str(row.get("modality") or "").strip().lower()
                chosen_mod: Modality = (
                    mod_ov
                    if mod_ov is not None
                    else (raw_mod if raw_mod in ("sfx", "bgm", "ambience") else eff_mod)  # type: ignore[assignment]
                )
                slug = _clean_slug(
                    str(row.get("set_slug") or p_en),
                    "bgm_track" if chosen_mod == "bgm" else "game_sfx",
                )
                sug_dur: float | None = None
                try:
                    if row.get("duration_sec") is not None:
                        v = float(row["duration_sec"])
                        if 0.3 <= v <= 180.0:
                            sug_dur = round(v, 2)
                except (TypeError, ValueError):
                    pass
                sug_bpm: int | None = None
                try:
                    if row.get("bpm") is not None:
                        bv = int(round(float(row["bpm"])))
                        if 40 <= bv <= 240:
                            sug_bpm = bv
                except (TypeError, ValueError):
                    pass
                res_obj = {
                    "prompt_en": p_en,
                    "set_slug": slug,
                    "modality": chosen_mod,
                    "suggested_duration_sec": sug_dur,
                    "suggested_bpm": sug_bpm,
                    "translator_backend": "gemini",
                }
                results[orig_idx] = res_obj
                scope = f"{eff_mod}:{mod_ov or ''}:gemini"
                if llm_http_client is None:
                    _TRANSLATION_CACHE[(raw_p.strip(), scope)] = dict(res_obj)
                    disk_updates[_disk_cache_key(raw_p.strip(), scope)] = dict(res_obj)
            if disk_updates:
                _save_disk_cache_entries(disk_updates)

    # Fill any remaining uncached/fallback items cleanly
    final: list[dict[str, Any]] = []
    for idx, (prompt, def_mod, mod_ov) in enumerate(items):
        if results[idx] is not None:
            final.append(results[idx])  # type: ignore[arg-type]
        else:
            final.append(
                translate_sound_prompt(
                    prompt,
                    default_modality=def_mod,
                    modality_override=mod_ov,
                    llm_http_client=llm_http_client,
                )
            )
    return final
