"""Game Design Document (GDD) text extraction, storage, and Gemini atmosphere analysis."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import httpx

from soundforge.core.env import load_dotenv_file
from soundforge.core.models import utc_now_iso

SUPPORTED_GDD_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".docx", ".pptx", ".md", ".txt", ".yaml", ".yml", ".json", ".csv", ".html", ".asset"}
)
_MAX_GDD_FILE_BYTES = 15 * 1024 * 1024
_MAX_DOC_CHARS = 24000
_MAX_COMBINED_LLM_CHARS = 9000

_GDD_SIGNAL_KEYWORDS: tuple[str, ...] = (
    "세계관",
    "배경",
    "분위기",
    "아트",
    "컨셉",
    "사운드",
    "음악",
    "bgm",
    "sfx",
    "오디오",
    "전투",
    "장르",
    "테마",
    "감성",
    "연출",
    "world",
    "setting",
    "atmosphere",
    "mood",
    "art",
    "visual",
    "audio",
    "sound",
    "music",
    "combat",
    "genre",
    "tone",
    "theme",
    "platform",
    "style",
)


def _compress_gdd_for_llm(content: str, max_chars: int) -> str:
    """Keep opening summary + highest audio/world-building signal paragraphs to cut LLM tokens."""
    cleaned = content.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    paras = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    if len(paras) <= 2:
        return cleaned[:max_chars]

    # Always keep the opening 1-2 paragraphs (title/elevator pitch)
    chosen_idx: list[int] = [0]
    used = len(paras[0])
    scored: list[tuple[int, int]] = []
    for idx in range(1, len(paras)):
        low = paras[idx].lower()
        hits = sum(1 for kw in _GDD_SIGNAL_KEYWORDS if kw in low)
        # Mildly favor earlier overview sections when ties occur
        score = hits * 10 + (3 if idx < 5 else 0)
        scored.append((score, idx))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))

    for _score, idx in scored:
        plen = len(paras[idx])
        if used + plen + 2 > max_chars:
            continue
        chosen_idx.append(idx)
        used += plen + 2
        if used >= int(max_chars * 0.94):
            break

    chosen_idx.sort()
    return "\n\n".join(paras[i] for i in chosen_idx)[:max_chars]


def _gdd_cache_path() -> Path:
    base = os.environ.get("SOUNDFORGE_HOME", "").strip()
    root = Path(base) if base else (Path.home() / ".soundforge")
    return root / "gdd_analysis_cache.json"


def _load_gdd_cache(key: str) -> dict[str, Any] | None:
    path = _gdd_cache_path()
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        val = data.get(key) if isinstance(data, dict) else None
        return dict(val) if isinstance(val, dict) else None
    except Exception:
        return None


def _save_gdd_cache(key: str, value: dict[str, Any]) -> None:
    path = _gdd_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, Any] = {}
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                existing = raw
        existing[key] = value
        if len(existing) > 100:
            keep = list(existing.keys())[-100:]
            existing = {k: existing[k] for k in keep}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass

_VALID_SETTINGS = {
    "eastern_historical",
    "dark_fantasy",
    "cozy_pastoral",
    "cyberpunk_scifi",
    "retro_8bit",
    "gothic_horror",
    "modern_tactical",
    "high_fantasy",
}
_VALID_ART_STYLES = {"realistic_3d", "stylized_3d", "stylized_2d", "pixel_retro", "minimal"}
_VALID_PLATFORMS = {"pc_console", "mobile", "web"}

_GDD_SYSTEM_PROMPT = """You are a senior Game Audio Director analyzing a game design document (GDD).
Read the provided game design document excerpt and optional developer notes, then infer the game's
atmosphere, emotional tone, world setting, visual style, and tailored audio direction.

Return STRICT JSON ONLY with these keys:
- "primary_genre": concise snake_case genre (prefer one of: action_rpg, eastern_wuxia, cozy_sim,
  retro_arcade, horror_mystery, scifi_action, modern_tactical, adventure_rpg, rhythm_puzzle,
  strategy_sim).
- "sub_genres": array of 0-2 short snake_case strings.
- "setting_era": MUST be one of: eastern_historical, dark_fantasy, cozy_pastoral, cyberpunk_scifi,
  retro_8bit, gothic_horror, modern_tactical, high_fantasy.
- "art_style": MUST be one of: realistic_3d, stylized_3d, stylized_2d, pixel_retro, minimal.
- "target_platform": MUST be one of: pc_console, mobile, web.
- "mood_summary_ko": 2-3 vivid Korean sentences summarizing the game's atmosphere, emotional vibe,
  and how its SFX and BGM should feel.
- "tone_keywords": array of 4-6 concise English sound-design tone adjectives
  (e.g. ["gritty", "restrained", "organic", "tense", "atmospheric"]).
- "materials_and_instruments": array of 4-8 concrete English acoustic materials & instruments
  (e.g. ["forged steel", "bamboo wood", "guqin", "taiko drum", "stone impact"]).
- "attack_and_reverb_notes": concise English transient & reverb direction (<= 16 words).
- "evidence": array of 3-5 concise Korean bullet strings citing concrete clues from the GDD.
"""


def _safe_doc_id(filename: str) -> str:
    stem = Path(filename).stem.strip()
    ext = Path(filename).suffix.lower().lstrip(".") or "txt"
    cleaned = re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", stem).strip("_")
    if not cleaned:
        cleaned = "game_doc"
    return f"{cleaned[:48]}_{ext}"


def _decode_plain_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _extract_docx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("유효한 .docx 문서가 아닙니다 (word/document.xml 없음).")
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p in root.iter():
        if p.tag.endswith("}p"):
            texts = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
            joined = "".join(texts).strip()
            if joined:
                paragraphs.append(joined)
    return "\n".join(paragraphs)


def _extract_pptx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        slide_names = [
            name
            for name in zf.namelist()
            if name.startswith("ppt/slides/slide") and name.endswith(".xml")
        ]
        if not slide_names:
            raise ValueError("유효한 .pptx 프레젠테이션이 아닙니다 (슬라이드 XML 없음).")

        def _slide_num(n: str) -> int:
            m = re.search(r"slide(\d+)\.xml$", n)
            return int(m.group(1)) if m else 0

        slides_out: list[str] = []
        for sname in sorted(slide_names, key=_slide_num):
            root = ET.fromstring(zf.read(sname))
            parts = [el.text.strip() for el in root.iter() if el.tag.endswith("}t") and el.text]
            if parts:
                slides_out.append(" ".join(parts))
    return "\n".join(slides_out)


def _extract_pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError(
            "PDF 기획서 분석을 위해 'pypdf' 패키지가 필요합니다 (pip install pypdf)."
        ) from exc

    reader = PdfReader(io.BytesIO(data))
    chunks: list[str] = []
    total = 0
    for page in reader.pages:
        txt = (page.extract_text() or "").strip()
        if txt:
            chunks.append(txt)
            total += len(txt)
            if total >= _MAX_DOC_CHARS:
                break
    return "\n\n".join(chunks)


def extract_text_from_gdd_bytes(filename: str, data: bytes) -> str:
    """Extract readable text from PDF, DOCX, PPTX, Markdown, TXT, YAML, JSON, or HTML GDD files."""
    if not data:
        raise ValueError("비어 있는 파일입니다.")
    if len(data) > _MAX_GDD_FILE_BYTES:
        raise ValueError("기획서 파일 크기는 15MB 이하만 지원합니다.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_GDD_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_GDD_EXTENSIONS))
        raise ValueError(f"지원하지 않는 파일 형식({ext})입니다. 지원 형식: {supported}")

    if ext == ".pdf":
        text = _extract_pdf_text(data)
    elif ext == ".docx":
        text = _extract_docx_text(data)
    elif ext == ".pptx":
        text = _extract_pptx_text(data)
    elif ext == ".html":
        raw = _decode_plain_text(data)
        text = re.sub(r"<[^>]+>", " ", raw)
    else:
        text = _decode_plain_text(data)

    cleaned = re.sub(r"[ \t]+\n", "\n", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned:
        raise ValueError(
            f"'{filename}'에서 텍스트를 추출하지 못했습니다 "
            "(스캔된 이미지 PDF인 경우 텍스트 기반 PDF/Word/Markdown을 올려주세요)."
        )
    return cleaned[:_MAX_DOC_CHARS]


def game_docs_dir(agent_dir: Path) -> Path:
    return agent_dir / "game_docs"


def save_game_doc(agent_dir: Path, filename: str, data: bytes) -> dict[str, Any]:
    """Extract and persist a game design doc under `.sound-agent/game_docs/`."""
    extracted = extract_text_from_gdd_bytes(filename, data)
    docs_dir = game_docs_dir(agent_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)

    doc_id = _safe_doc_id(filename)
    txt_path = docs_dir / f"{doc_id}.txt"
    meta_path = docs_dir / f"{doc_id}.meta.json"

    preview = re.sub(r"\s+", " ", extracted)[:180]
    meta = {
        "doc_id": doc_id,
        "filename": Path(filename).name,
        "char_count": len(extracted),
        "size_bytes": len(data),
        "preview": preview,
        "uploaded_at": utc_now_iso(),
    }
    txt_path.write_text(extracted, encoding="utf-8")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def list_game_docs(agent_dir: Path) -> list[dict[str, Any]]:
    """List persisted GDD metadata records sorted by upload time descending."""
    docs_dir = game_docs_dir(agent_dir)
    if not docs_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for meta_path in sorted(docs_dir.glob("*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and meta.get("doc_id"):
                items.append(meta)
        except Exception:
            continue
    items.sort(key=lambda x: str(x.get("uploaded_at", "")), reverse=True)
    return items


def load_game_docs_text(agent_dir: Path) -> list[tuple[str, str]]:
    """Return `[(filename, extracted_text), ...]` for all stored GDDs."""
    docs_dir = game_docs_dir(agent_dir)
    if not docs_dir.is_dir():
        return []
    out: list[tuple[str, str]] = []
    for meta in list_game_docs(agent_dir):
        doc_id = str(meta["doc_id"])
        txt_path = docs_dir / f"{doc_id}.txt"
        if txt_path.is_file():
            try:
                out.append((str(meta.get("filename") or doc_id), txt_path.read_text("utf-8")))
            except OSError:
                continue
    return out


def delete_game_doc(agent_dir: Path, doc_id: str) -> bool:
    """Remove a stored GDD and its metadata safely inside `.sound-agent/game_docs/`."""
    docs_dir = game_docs_dir(agent_dir).resolve()
    if not docs_dir.is_dir():
        return False
    safe_id = Path(doc_id).name
    txt_path = (docs_dir / f"{safe_id}.txt").resolve()
    meta_path = (docs_dir / f"{safe_id}.meta.json").resolve()
    removed = False
    for p in (txt_path, meta_path):
        try:
            p.relative_to(docs_dir)
        except ValueError:
            continue
        if p.is_file():
            p.unlink()
            removed = True
    return removed


def _extract_json_obj(text: str) -> dict[str, Any] | None:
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


def analyze_gdd_with_gemini(
    docs: list[tuple[str, str]],
    *,
    user_description: str = "",
    http_client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    """Use Gemini (free tier) to deeply infer game mood, setting, and sound direction from GDDs."""
    load_dotenv_file()
    api_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    if not api_key:
        return None

    sections: list[str] = []
    if user_description.strip():
        sections.append(f"[Developer Summary]\n{user_description.strip()}")

    remaining = _MAX_COMBINED_LLM_CHARS
    per_doc_cap = max(2000, remaining // max(1, len(docs)))
    for fname, content in docs:
        snippet = _compress_gdd_for_llm(content, min(per_doc_cap, remaining))
        if snippet:
            sections.append(f"[Document: {fname}]\n{snippet}")
            remaining -= len(snippet)
            if remaining <= 0:
                break

    if not sections:
        return None

    combined_text = "\n\n".join(sections)
    cache_key = hashlib.sha256(combined_text.encode("utf-8")).hexdigest()[:24]
    if http_client is None:
        cached = _load_gdd_cache(cache_key)
        if cached is not None:
            return cached

    configured = os.environ.get("SOUNDFORGE_GEMINI_MODEL", "").strip()
    candidate_models = (
        [configured] if configured else ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
    )
    body = {
        "systemInstruction": {"parts": [{"text": _GDD_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": combined_text}]}],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json",
            "maxOutputTokens": 700,
        },
    }

    parsed: dict[str, Any] | None = None
    try:
        for model in candidate_models:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                f"?key={api_key}"
            )
            if http_client is not None:
                resp = http_client.post(url, json=body, timeout=15.0)
            else:
                with httpx.Client() as client:
                    resp = client.post(url, json=body, timeout=15.0)
            if resp.status_code == 404:
                continue
            if resp.status_code != 200:
                return None
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = _extract_json_obj(str(text))
            if parsed is not None:
                break
    except Exception:
        return None

    if not parsed:
        return None

    setting = str(parsed.get("setting_era") or "").strip().lower()
    art = str(parsed.get("art_style") or "").strip().lower()
    plat = str(parsed.get("target_platform") or "").strip().lower()
    primary = re.sub(r"[^a-z0-9_]+", "_", str(parsed.get("primary_genre") or "").strip().lower())
    primary = primary.strip("_")

    def _clean_str_list(val: Any, limit: int = 8) -> list[str]:
        if not isinstance(val, list):
            return []
        return [str(x).strip() for x in val if str(x).strip()][:limit]

    result = {
        "primary_genre": primary or None,
        "sub_genres": _clean_str_list(parsed.get("sub_genres"), limit=3),
        "setting_era": setting if setting in _VALID_SETTINGS else None,
        "art_style": art if art in _VALID_ART_STYLES else None,
        "target_platform": plat if plat in _VALID_PLATFORMS else None,
        "mood_summary_ko": str(parsed.get("mood_summary_ko") or "").strip(),
        "tone_keywords": _clean_str_list(parsed.get("tone_keywords"), limit=6),
        "materials_and_instruments": _clean_str_list(
            parsed.get("materials_and_instruments"), limit=8
        ),
        "attack_and_reverb_notes": str(parsed.get("attack_and_reverb_notes") or "").strip(),
        "evidence": _clean_str_list(parsed.get("evidence"), limit=5),
    }
    if http_client is None:
        _save_gdd_cache(cache_key, result)
    return result
