"""FastAPI HTTP GPU Generation Worker (runs locally on 127.0.0.1, LAN GPU PC, or Modal).

Serves the 2 commercial-safe open-source AI models + CLAP 512D texture embedder:
  - SFX   : stabilityai/stable-audio-open-small
  - BGM   : ace-step/ACE-Step-1.5
  - Embed : laion/clap-htsat-unfused
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import inspect
import os
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from soundforge.core.env import load_dotenv_file
from soundforge.providers.worker_client import WORKER_BGM_MODEL_CATALOG, WORKER_MODEL_CATALOG
from soundforge.worker.embedder import ClapAudioEmbedder
from soundforge.worker.engines import (
    AceStepBgmEngine,
    StableAudioOpen10Engine,
    StableAudioOpenSmallEngine,
)


class GenerateSfxRequest(BaseModel):
    """HTTP contract accepted by `/generate/sfx`."""

    model_key: Literal["stable_audio_open_small", "stable_audio_open_1_0"] = (
        "stable_audio_open_small"
    )
    prompt: str = Field(..., min_length=1, max_length=2000)
    duration_sec: float = Field(default=1.5, gt=0.0, le=47.0)
    seed: int | None = None
    negative_prompt: str | None = None


class GenerateBgmRequest(BaseModel):
    """HTTP contract accepted by `/generate/bgm`."""

    model_key: Literal["ace_step_1_5"] = "ace_step_1_5"
    prompt: str = Field(..., min_length=1, max_length=2000)
    duration_sec: float = Field(default=36.0, ge=2.0, le=300.0)
    bpm: int | None = Field(default=None, ge=40, le=240)
    instrumental: bool = True
    seed: int | None = None
    lyrics: str = ""
    negative_prompt: str | None = None
    quality_mode: Literal["ultra", "high", "fast"] = "ultra"
    task_type: Literal["text2music", "cover", "repaint"] = "text2music"
    reference_audio_b64: str | None = None
    src_audio_b64: str | None = None
    audio_cover_strength: float = Field(default=0.72, ge=0.05, le=1.0)
    repainting_start: float | None = Field(default=None, ge=0.0)
    repainting_end: float | None = Field(default=None, ge=0.0)


class GenerateBgmBatchRequest(GenerateBgmRequest):
    """HTTP contract accepted by `/generate/bgm/batch` (parallel GPU batch + inline CLAP)."""

    batch_size: int = Field(default=2, ge=1, le=4)
    include_clap: bool = False


class EmbedAudioRequest(BaseModel):
    """HTTP contract accepted by `/embed/audio` (base64 WAV + optional prompt)."""

    audio_b64: str = Field(..., min_length=16)
    prompt: str | None = None


def create_worker_app(
    *,
    sfx_engine: Any | None = None,
    sfx_hq_engine: Any | None = None,
    bgm_engine: Any | None = None,
    clap_embedder: ClapAudioEmbedder | None = None,
) -> FastAPI:
    """Create the SoundForge HTTP generation worker FastAPI application."""
    load_dotenv_file()
    worker_app = FastAPI(
        title="CueCraft Generation Worker",
        version="0.3.0",
        description="Commercial-safe Stable Audio SFX + ACE-Step 1.5 XL-SFT BGM + CLAP worker.",
    )
    stable_audio_sfx = sfx_engine or StableAudioOpenSmallEngine()
    stable_audio_hq = sfx_hq_engine or (
        sfx_engine if sfx_engine is not None else StableAudioOpen10Engine()
    )
    ace_step_bgm = bgm_engine or AceStepBgmEngine()
    embedder = clap_embedder or ClapAudioEmbedder()

    def _detect_ready_models() -> tuple[list[str], list[str]]:
        ready_sfx: list[str] = []
        ready_bgm: list[str] = []
        if sfx_engine is not None or sfx_hq_engine is not None:
            ready_sfx.extend(["stable_audio_open_small", "stable_audio_open_1_0"])
        elif importlib.util.find_spec("stable_audio_tools") is not None:
            hf_tok = bool(os.environ.get("HF_TOKEN", "").strip())
            hf_home = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
            hf_hub = Path(hf_home) / "hub"
            if hf_tok or (hf_hub / "models--stabilityai--stable-audio-open-small").is_dir():
                ready_sfx.append("stable_audio_open_small")
            if hf_tok or (hf_hub / "models--stabilityai--stable-audio-open-1.0").is_dir():
                ready_sfx.append("stable_audio_open_1_0")
        if bgm_engine is not None or importlib.util.find_spec("acestep") is not None:
            ready_bgm.append("ace_step_1_5")
        return sorted(set(ready_sfx)), sorted(ready_bgm)

    @worker_app.get("/health")
    def health() -> dict[str, object]:
        caps = ["generate_sfx", "generate_bgm", "generate_bgm_batch"]
        if embedder.is_available():
            caps.append("embed_audio")
        ready_sfx, ready_bgm = _detect_ready_models()
        return {
            "status": "ok",
            "capabilities": caps,
            "sfx_models": sorted(WORKER_MODEL_CATALOG.keys()),
            "bgm_models": sorted(WORKER_BGM_MODEL_CATALOG.keys()),
            "ready_sfx_models": ready_sfx,
            "ready_bgm_models": ready_bgm,
            "models": sorted([*WORKER_MODEL_CATALOG.keys(), *WORKER_BGM_MODEL_CATALOG.keys()]),
        }

    @worker_app.get("/capabilities")
    def capabilities() -> dict[str, object]:
        combined = {**WORKER_MODEL_CATALOG, **WORKER_BGM_MODEL_CATALOG}
        return {
            key: {
                "provider_id": cap.provider_id,
                "model_id": cap.model_id,
                "modalities": list(cap.modalities),
                "max_duration_sec": cap.max_duration_sec,
                "license_id": cap.license_id,
                "commercial_cleared": cap.commercial_cleared,
                "requires_hf_token": cap.requires_hf_token,
                "terms_url": cap.terms_url,
            }
            for key, cap in combined.items()
        }

    @worker_app.post("/generate/sfx")
    def generate_sfx(req: GenerateSfxRequest) -> Response:
        target_engine = (
            stable_audio_hq if req.model_key == "stable_audio_open_1_0" else stable_audio_sfx
        )
        try:
            output = target_engine.generate(
                prompt=req.prompt,
                duration_sec=req.duration_sec,
                seed=req.seed,
                negative_prompt=req.negative_prompt,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

        return Response(
            content=output.wav_bytes,
            media_type="audio/wav",
            headers={
                "X-SoundForge-Model-Id": output.model_id,
                "X-SoundForge-License-Id": output.license_id,
                "X-SoundForge-Seed": str(output.seed),
                "X-SoundForge-Duration-Ms": str(output.duration_ms),
                "X-SoundForge-Cost-Usd": "0.0",
            },
        )

    def _build_bgm_kwargs(
        fn: Any, req: GenerateBgmRequest, *, seed_override: int | None = None
    ) -> dict[str, Any]:
        full_kwargs: dict[str, Any] = {
            "prompt": req.prompt,
            "duration_sec": req.duration_sec,
            "bpm": req.bpm,
            "instrumental": req.instrumental,
            "seed": seed_override if seed_override is not None else req.seed,
            "lyrics": req.lyrics,
            "negative_prompt": req.negative_prompt,
            "quality_mode": req.quality_mode,
            "task_type": req.task_type,
            "reference_audio_b64": req.reference_audio_b64,
            "src_audio_b64": req.src_audio_b64,
            "audio_cover_strength": req.audio_cover_strength,
            "repainting_start": req.repainting_start,
            "repainting_end": req.repainting_end,
        }
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                return full_kwargs
            return {k: v for k, v in full_kwargs.items() if k in params}
        except (TypeError, ValueError):
            return full_kwargs

    @worker_app.post("/generate/bgm")
    def generate_bgm(req: GenerateBgmRequest) -> Response:
        gen_kwargs = _build_bgm_kwargs(ace_step_bgm.generate, req)
        try:
            output = ace_step_bgm.generate(**gen_kwargs)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

        return Response(
            content=output.wav_bytes,
            media_type="audio/wav",
            headers={
                "X-SoundForge-Model-Id": output.model_id,
                "X-SoundForge-License-Id": output.license_id,
                "X-SoundForge-Seed": str(output.seed),
                "X-SoundForge-Duration-Ms": str(output.duration_ms),
                "X-SoundForge-Cost-Usd": "0.0",
                "X-SoundForge-Dit-Config": getattr(output, "dit_config", ""),
                "X-SoundForge-Quality-Mode": getattr(output, "quality_mode", req.quality_mode),
            },
        )

    @worker_app.post("/generate/bgm/batch")
    def generate_bgm_batch(req: GenerateBgmBatchRequest) -> dict[str, Any]:
        try:
            if hasattr(ace_step_bgm, "generate_batch"):
                b_kwargs = _build_bgm_kwargs(ace_step_bgm.generate_batch, req)
                b_kwargs["batch_size"] = req.batch_size
                outputs = ace_step_bgm.generate_batch(**b_kwargs)
            else:
                outputs = []
                for idx in range(req.batch_size):
                    s = (req.seed + idx) if req.seed is not None else None
                    outputs.append(
                        ace_step_bgm.generate(
                            **_build_bgm_kwargs(ace_step_bgm.generate, req, seed_override=s)
                        )
                    )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

        items: list[dict[str, Any]] = []
        can_clap = req.include_clap and embedder.is_available()
        for out in outputs:
            clap_obj: dict[str, Any] | None = None
            if can_clap:
                try:
                    clap_obj = embedder.embed_audio(out.wav_bytes, prompt=req.prompt)
                except Exception:
                    clap_obj = None
            items.append(
                {
                    "audio_b64": base64.b64encode(out.wav_bytes).decode("ascii"),
                    "seed": out.seed,
                    "duration_ms": out.duration_ms,
                    "model_id": out.model_id,
                    "license_id": out.license_id,
                    "dit_config": getattr(out, "dit_config", ""),
                    "quality_mode": getattr(out, "quality_mode", req.quality_mode),
                    "cost_usd": 0.0,
                    "clap_embedding": clap_obj,
                }
            )
        return {"items": items}

    @worker_app.post("/embed/audio")
    def embed_audio(req: EmbedAudioRequest) -> dict[str, object]:
        try:
            wav_bytes = base64.b64decode(req.audio_b64.encode("ascii"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}") from exc
        try:
            return embedder.embed_audio(wav_bytes, prompt=req.prompt)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    return worker_app


app = create_worker_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SoundForge HTTP Generation Worker.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN).")
    parser.add_argument("--port", type=int, default=8100, help="Port number (default: 8100).")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
