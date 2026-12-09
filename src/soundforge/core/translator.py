"""Zero-cost-first Korean -> English sound-design prompt translator.

Translation priority chain (never raises; always falls back cleanly):
  1. English input -> pass through verbatim (0 API calls)
  2. GEMINI_API_KEY (Google AI Studio free tier, 0 KRW) -> gemini-2.5-flash-lite
  3. OLLAMA_URL (local 0 KRW LLM) -> qwen2.5:3b (configurable)
  4. OPENAI_API_KEY -> gpt-4o-mini (or OpenAI-compatible endpoint)
  5. Built-in expanded Korean sound-design & material dictionary (0 KRW, offline)
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal

import httpx

from soundforge.core.env import load_dotenv_file

Modality = Literal["sfx", "bgm", "ambience"]

_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_TRANSLATION_CACHE: dict[tuple[str, str], dict[str, Any]] = {}

_SYSTEM_PROMPT = (
    "You are a veteran game sound designer translating Korean audio requests into vivid, "
    "concrete English prompts for Stable Audio Open Small (SFX/Ambience) or ACE-Step 1.5 (BGM). "
    "Return ONLY valid JSON with keys: "
    '"prompt_en" (vivid English sound design description specifying material, acoustic action, '
    "attack transient, body, and tail/reverb; end SFX with 'game sfx' and BGM with "
    "'loopable instrumental'), "
    '"set_slug" (short lowercase ASCII snake_case 2-4 words, e.g. water_drop_click), '
    '"modality" ("sfx" | "bgm" | "ambience"), '
    '"duration_sec" (number: 0.4-1.0 for UI clicks, 1.0-3.0 for action SFX, 8-10 for ambience, '
    "16-30 for BGM). Preserve every material/texture metaphor faithfully (e.g. water droplet, "
    "wood knock, glass chime)."
)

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
    # BGM / Scenes / Genres
    ("보스전", "intense dramatic boss battle theme", "boss_battle"),
    ("보스", "dramatic boss battle", "boss"),
    ("전투", "energetic action combat", "combat"),
    ("마을", "cozy peaceful village theme", "village"),
    ("여관", "warm cozy acoustic tavern theme", "tavern"),
    ("필드", "adventurous exploration field theme", "field"),
    ("던전", "dark mysterious dungeon atmosphere", "dungeon"),
    ("동굴", "echoing dark cave atmosphere", "cave"),
    ("타이틀", "memorable epic main title theme", "title_theme"),
    ("엔딩", "emotional nostalgic ending theme", "ending_theme"),
    ("무협", "eastern wuxia martial arts traditional", "wuxia"),
    ("동양", "eastern traditional instruments", "eastern"),
    ("판타지", "epic fantasy orchestral", "fantasy"),
    ("오케스트라", "rich orchestral strings brass percussion", "orchestra"),
    ("피아노", "expressive acoustic piano", "piano"),
    ("기타", "warm acoustic guitar", "guitar"),
    ("레트로", "retro 8-bit chiptune arcade", "retro"),
    ("픽셀", "retro pixel arcade", "pixel"),
    ("사이버펑크", "cyberpunk neon analog synth", "cyberpunk"),
    ("우주", "sci-fi cosmic space synth", "scifi"),
    ("공포", "eerie dark horror suspense", "horror"),
    ("숲속", "calm forest nature ambience", "forest"),
    ("숲", "calm forest nature ambience", "forest"),
    ("파도", "gentle ocean waves ambience", "ocean"),
    ("모닥불", "warm crackling campfire ambience", "campfire"),
    ("환경음", "seamless natural ambience loop", "ambience"),
    ("배경음악", "loopable instrumental background music", "bgm"),
    ("배경음", "loopable instrumental background music", "bgm"),
    ("브금", "loopable instrumental background music", "bgm"),
    # Adjectives / Acoustic Envelope Modifiers (kept last so nouns name the slug)
    ("청량한", "refreshing bright crystal clear", ""),
    ("맑은", "clear pure bell-like", ""),
    ("경쾌한", "light snappy upbeat", ""),
    ("쫀득한", "elastic bouncy resonant", ""),
    ("귀여운", "cute bright playful", ""),
    ("긴장감", "tense suspenseful urgent", ""),
    ("웅장한", "epic grand cinematic", ""),
    ("어두운", "dark moody brooding", ""),
    ("평화로운", "peaceful gentle calm", ""),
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


def _translate_via_gemini(
    prompt: str,
    *,
    api_key: str,
    modality_hint: Modality | None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    configured = os.environ.get("SOUNDFORGE_GEMINI_MODEL", "").strip()
    candidate_models = (
        [configured]
        if configured
        else ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
    )
    user_msg = f"Korean request: {prompt}"
    if modality_hint:
        user_msg += f"\nPreferred modality: {modality_hint}"
    body = {
        "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "maxOutputTokens": 240,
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
    http_client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    model = os.environ.get("SOUNDFORGE_OLLAMA_MODEL", "qwen2.5:3b").strip()
    url = f"{ollama_url.rstrip('/')}/api/chat"
    user_msg = f"Korean request: {prompt}"
    if modality_hint:
        user_msg += f"\nPreferred modality: {modality_hint}"
    body = {
        "model": model,
        "format": "json",
        "stream": False,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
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
    http_client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    base = os.environ.get("SOUNDFORGE_OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("SOUNDFORGE_OPENAI_MODEL", "gpt-4o-mini").strip()
    url = f"{base}/chat/completions"
    user_msg = f"Korean request: {prompt}"
    if modality_hint:
        user_msg += f"\nPreferred modality: {modality_hint}"
    body = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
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
            en_parts.append("expressive game background music")
        elif modality == "ambience":
            en_parts.append("natural game atmosphere")
        else:
            en_parts.append("crisp game sound effect")

    suffix = (
        "loopable instrumental"
        if modality == "bgm"
        else ("seamless ambience loop" if modality == "ambience" else "game sfx")
    )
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
    cache_key = (raw, f"{modality_override or ''}:{preferred_backend}")
    if llm_http_client is None and cache_key in _TRANSLATION_CACHE:
        return dict(_TRANSLATION_CACHE[cache_key])

    llm_data: dict[str, Any] | None = None
    backend = "local_dict"

    if gemini_key:
        llm_data = _translate_via_gemini(
            raw,
            api_key=gemini_key,
            modality_hint=modality_override,
            http_client=llm_http_client,
        )
        if llm_data is not None:
            backend = "gemini"
    elif ollama_url:
        llm_data = _translate_via_ollama(
            raw,
            ollama_url=ollama_url,
            modality_hint=modality_override,
            http_client=llm_http_client,
        )
        if llm_data is not None:
            backend = "ollama"
    elif openai_key:
        llm_data = _translate_via_openai(
            raw,
            api_key=openai_key,
            modality_hint=modality_override,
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
        result = {
            "prompt_en": prompt_en,
            "set_slug": slug,
            "modality": chosen_mod,
            "suggested_duration_sec": sug_dur,
            "translator_backend": backend,
        }
    else:
        prompt_en, slug = translate_korean_with_dictionary(raw, modality=eff_mod)
        result = {
            "prompt_en": prompt_en,
            "set_slug": slug,
            "modality": eff_mod,
            "suggested_duration_sec": None,
            "translator_backend": "local_dict",
        }

    if llm_http_client is None:
        _TRANSLATION_CACHE[cache_key] = dict(result)
    return result
