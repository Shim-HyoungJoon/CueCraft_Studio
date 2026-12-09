"""Modal Serverless GPU Worker for SoundForge Agent (NVIDIA T4/L4, Scale-to-Zero).

Serves commercial-safe Combination B models + CLAP 512D texture embedder over the exact
same HTTP contract used by the local worker:
  - SFX   : stabilityai/stable-audio-open-small (Stability Community License, <$1M revenue)
  - BGM   : ace-step/ACE-Step-1.5 (MIT License)
  - Embed : laion/clap-htsat-unfused (512D audio-text texture embeddings for Step 3 learning)

Deploy once:
    pip install modal
    modal setup
    modal secret create huggingface HF_TOKEN=hf_xxxxxxxx
    modal deploy deploy/modal_worker.py

Then paste the printed HTTPS URL (`https://<workspace>--soundforge-gpu-worker-api.modal.run`)
into SoundForge Web Studio -> "워커 설정 (Local/Modal)" -> mode=remote.
"""

from __future__ import annotations

import gc
import io
import math
import os
import random
import sys
import tempfile
import types
from pathlib import Path
from typing import Literal

import modal

APP_NAME = "soundforge-gpu-worker"
CACHE_MOUNT = "/cache"
GPU_TYPE = os.environ.get("SOUNDFORGE_MODAL_GPU", "L4")

app = modal.App(APP_NAME)
model_volume = modal.Volume.from_name("soundforge-model-cache", create_if_missing=True)

worker_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libsndfile1")
    .pip_install(
        "fastapi>=0.115.0",
        "pydantic>=2.7.0",
        "numpy>=1.26.0",
        "soundfile>=0.12.1",
        "scipy>=1.13.0",
        "torch>=2.5.0",
        "torchaudio>=2.5.0",
        "torchcodec>=0.2.0",
        "einops>=0.8.0",
        "einops-exts>=0.0.4",
        "transformers>=4.46.0",
        "diffusers>=0.32.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "huggingface-hub>=0.25.0",
        "alias-free-torch>=0.0.6",
        "vector-quantize-pytorch>=1.20.0",
        "local-attention>=1.9.0",
        "x-transformers>=1.42.0",
        "ema-pytorch>=0.5.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "tqdm>=4.66.0",
        "torchdiffeq>=0.2.4",
        "torchsde>=0.2.6",
        "loguru>=0.7.3",
        "diskcache>=5.6.3",
        "numba>=0.60.0",
        "matplotlib>=3.8.0",
        "soxr>=0.5.0",
        "librosa>=0.10.2",
        "toml>=0.10.2",
        "pyyaml>=6.0.1",
    )
    .run_commands(
        "pip install --no-deps k-diffusion stable-audio-tools",
        "git clone --depth 1 https://github.com/ace-step/ACE-Step-1.5.git /opt/ACE-Step-1.5",
        "pip install --no-deps -e /opt/ACE-Step-1.5 || true",
    )
    .env(
        {
            "HF_HOME": f"{CACHE_MOUNT}/huggingface",
            "ACESTEP_PROJECT_ROOT": f"{CACHE_MOUNT}/acestep",
            "ACESTEP_CHECKPOINT_DIR": f"{CACHE_MOUNT}/acestep/checkpoints",
        }
    )
)


@app.cls(
    image=worker_image,
    gpu=GPU_TYPE,
    scaledown_window=60,
    timeout=600,
    volumes={CACHE_MOUNT: model_volume},
    secrets=[modal.Secret.from_name("huggingface")],
)
class SoundForgeGpuWorker:
    """Scale-to-zero NVIDIA GPU worker serving Stable Audio Open Small + ACE-Step 1.5."""

    @modal.enter()
    def startup(self) -> None:
        self.sfx_model = None
        self.sfx_config = None
        self.ace_dit = None
        self.ace_llm = None
        self.clap_model = None
        self.clap_processor = None
        if "k_diffusion" not in sys.modules:
            sys.modules["k_diffusion"] = types.ModuleType("k_diffusion")

    def _run_sfx(
        self, prompt: str, duration_sec: float, seed: int | None
    ) -> tuple[bytes, int, int]:
        import numpy as np
        import soundfile as sf
        import torch
        from einops import rearrange
        from huggingface_hub import login
        from stable_audio_tools import get_pretrained_model
        from stable_audio_tools.inference.generation import generate_diffusion_cond

        # Free BGM handlers if loaded to keep L4 24GB headroom clean
        if self.ace_dit is not None or self.ace_llm is not None:
            self.ace_dit = None
            self.ace_llm = None
            gc.collect()
            torch.cuda.empty_cache()

        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            login(token=hf_token, add_to_git_credential=False)

        if self.sfx_model is None:
            model, cfg = get_pretrained_model("stabilityai/stable-audio-open-small")
            self.sfx_model = model.to("cuda").eval()
            self.sfx_config = cfg
            model_volume.commit()

        actual_seed = seed if seed is not None else random.randint(1, 2_000_000_000)
        dur = max(0.5, min(float(duration_sec), 11.0))
        sr = int(self.sfx_config["sample_rate"])
        sample_size = int(self.sfx_config["sample_size"])

        with torch.inference_mode():
            sampled = generate_diffusion_cond(
                self.sfx_model,
                steps=8,
                cfg_scale=1.0,
                conditioning=[{"prompt": prompt, "seconds_total": dur}],
                sample_size=sample_size,
                sampler_type="pingpong",
                seed=actual_seed,
                device="cuda",
                return_latents=True,
            )
            pre = self.sfx_model.pretransform
            ratio = int(getattr(pre, "downsampling_ratio", 2048))
            needed = min(sampled.shape[-1], max(8, int(math.ceil((dur * sr) / ratio)) + 4))
            sliced = sampled[:, :, :needed].to(next(pre.parameters()).dtype)
            output = pre.decode(sliced)

        audio = rearrange(output, "b d n -> (b n) d").to(torch.float32).cpu().numpy()
        audio = audio[: min(audio.shape[0], int(round(dur * sr))), :]
        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        ceiling = 10.0 ** (-1.0 / 20.0)
        if peak > ceiling:
            audio = (audio / peak) * ceiling
        audio = np.clip(audio, -1.0, 1.0)

        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
        dur_ms = int(round((audio.shape[0] / sr) * 1000.0))
        torch.cuda.empty_cache()
        return buf.getvalue(), actual_seed, dur_ms

    def _run_bgm(
        self,
        prompt: str,
        duration_sec: float,
        bpm: int | None,
        instrumental: bool,
        seed: int | None,
        lyrics: str,
    ) -> tuple[bytes, int, int]:
        import soundfile as sf
        import torch

        if "/opt/ACE-Step-1.5" not in sys.path:
            sys.path.insert(0, "/opt/ACE-Step-1.5")
        from acestep.handler import AceStepHandler
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        from acestep.llm_inference import LLMHandler

        # Free SFX VRAM before loading ACE-Step on 24GB L4
        if self.sfx_model is not None:
            del self.sfx_model
            self.sfx_model = None
            gc.collect()
            torch.cuda.empty_cache()

        project_root = os.environ["ACESTEP_PROJECT_ROOT"]
        ckpt_dir = os.environ["ACESTEP_CHECKPOINT_DIR"]
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

        if self.ace_dit is None:
            dit = AceStepHandler()
            dit.initialize_service(
                project_root=project_root,
                config_path="acestep-v15-turbo",
                device="cuda",
            )
            self.ace_dit = dit
        if self.ace_llm is None:
            llm = LLMHandler()
            llm.initialize(
                checkpoint_dir=ckpt_dir,
                lm_model_path="acestep-5Hz-lm-0.6B",
                backend="pt",
                device="cuda",
            )
            self.ace_llm = llm
            model_volume.commit()

        actual_seed = seed if seed is not None else random.randint(1, 2_000_000_000)
        dur = max(5.0, min(float(duration_sec), 300.0))
        params = GenerationParams(
            caption=prompt,
            lyrics="[Instrumental]" if instrumental else (lyrics or "[Instrumental]"),
            bpm=bpm,
            duration=int(round(dur)),
            seed=actual_seed,
        )
        gen_cfg = GenerationConfig(batch_size=1, audio_format="wav")

        with tempfile.TemporaryDirectory(prefix="modal_acestep_") as td:
            result = generate_music(
                dit_handler=self.ace_dit,
                llm_handler=self.ace_llm,
                params=params,
                config=gen_cfg,
                save_dir=td,
            )
            if not getattr(result, "success", False) or not getattr(result, "audios", None):
                raise RuntimeError(f"ACE-Step 1.5 failed: {getattr(result, 'error', 'unknown')}")
            audio_path = Path(result.audios[0]["path"])
            wav_bytes = audio_path.read_bytes()
            info = sf.info(str(audio_path))
            torch.cuda.empty_cache()
            return wav_bytes, actual_seed, int(round(info.duration * 1000.0))

    def _run_embed(self, wav_bytes: bytes, prompt: str | None = None) -> dict[str, object]:
        import numpy as np
        import soundfile as sf
        import torch
        from scipy import signal
        from transformers import ClapModel, ClapProcessor

        samples, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
        mono = np.mean(samples, axis=1).astype(np.float32)
        target_sr = 48000
        if sr != target_sr and mono.size > 0:
            new_len = max(1, int(round(mono.shape[0] * (target_sr / float(sr)))))
            mono = signal.resample(mono, new_len).astype(np.float32)

        clap_id = os.environ.get("SOUNDFORGE_CLAP_MODEL", "laion/clap-htsat-unfused")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.clap_model is None or self.clap_processor is None:
            self.clap_processor = ClapProcessor.from_pretrained(clap_id)
            self.clap_model = ClapModel.from_pretrained(clap_id).to(device).eval()
            model_volume.commit()

        def _l2(vec: np.ndarray) -> np.ndarray:
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(arr))
            return arr / norm if norm > 1e-12 else arr

        with torch.inference_mode():
            a_inputs = self.clap_processor(
                audios=mono, sampling_rate=target_sr, return_tensors="pt"
            )
            a_inputs = {k: v.to(device) for k, v in a_inputs.items()}
            a_feat = self.clap_model.get_audio_features(**a_inputs)
            audio_vec = _l2(a_feat[0].detach().cpu().numpy())

            text_align: float | None = None
            if prompt and prompt.strip():
                t_inputs = self.clap_processor(
                    text=[prompt.strip()], return_tensors="pt", padding=True
                )
                t_inputs = {k: v.to(device) for k, v in t_inputs.items()}
                t_feat = self.clap_model.get_text_features(**t_inputs)
                text_vec = _l2(t_feat[0].detach().cpu().numpy())
                text_align = round(float(np.dot(audio_vec, text_vec)), 4)

        return {
            "model_key": "clap_htsat_512d",
            "dim": int(audio_vec.size),
            "audio_embedding": [round(float(x), 6) for x in audio_vec],
            "text_alignment": text_align,
        }

    @modal.asgi_app()
    def api(self):
        import base64

        from fastapi import FastAPI, HTTPException, Response
        from pydantic import BaseModel, Field

        web = FastAPI(title=f"SoundForge Modal {GPU_TYPE} GPU Worker")

        class SfxReq(BaseModel):
            model_key: Literal["stable_audio_open_small"] = "stable_audio_open_small"
            prompt: str = Field(..., min_length=1, max_length=2000)
            duration_sec: float = Field(default=1.5, gt=0.0, le=11.0)
            seed: int | None = None
            negative_prompt: str | None = None

        class BgmReq(BaseModel):
            model_key: Literal["ace_step_1_5"] = "ace_step_1_5"
            prompt: str = Field(..., min_length=1, max_length=2000)
            duration_sec: float = Field(default=30.0, ge=5.0, le=300.0)
            bpm: int | None = Field(default=None, ge=40, le=240)
            instrumental: bool = True
            seed: int | None = None
            lyrics: str = ""

        class EmbedReq(BaseModel):
            audio_b64: str = Field(..., min_length=16)
            prompt: str | None = None

        @web.get("/health")
        def health():
            return {
                "status": "ok",
                "gpu": f"NVIDIA {GPU_TYPE} (Modal Serverless)",
                "capabilities": ["generate_sfx", "generate_bgm", "embed_audio"],
                "sfx_models": ["stable_audio_open_small"],
                "bgm_models": ["ace_step_1_5"],
                "ready_sfx_models": ["stable_audio_open_small"],
                "ready_bgm_models": ["ace_step_1_5"],
                "embedding_models": ["clap_htsat_512d"],
            }

        @web.get("/capabilities")
        def capabilities():
            return {
                "stable_audio_open_small": {
                    "provider_id": "remote_worker",
                    "model_id": "stabilityai/stable-audio-open-small",
                    "modalities": ["sfx", "ambience"],
                    "max_duration_sec": 11.0,
                    "license_id": "stability-community-1m",
                    "commercial_cleared": True,
                },
                "ace_step_1_5": {
                    "provider_id": "remote_worker",
                    "model_id": "ace-step/ACE-Step-1.5",
                    "modalities": ["bgm", "ambience"],
                    "max_duration_sec": 300.0,
                    "license_id": "MIT",
                    "commercial_cleared": True,
                },
            }

        @web.post("/generate/sfx")
        def generate_sfx(req: SfxReq):
            try:
                wav, used_seed, dur_ms = self._run_sfx(req.prompt, req.duration_sec, req.seed)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
            return Response(
                content=wav,
                media_type="audio/wav",
                headers={
                    "X-SoundForge-Model-Id": "stabilityai/stable-audio-open-small",
                    "X-SoundForge-License-Id": "stability-community-1m",
                    "X-SoundForge-Seed": str(used_seed),
                    "X-SoundForge-Duration-Ms": str(dur_ms),
                    "X-SoundForge-Cost-Usd": "0.004",
                },
            )

        @web.post("/generate/bgm")
        def generate_bgm(req: BgmReq):
            try:
                wav, used_seed, dur_ms = self._run_bgm(
                    req.prompt, req.duration_sec, req.bpm, req.instrumental, req.seed, req.lyrics
                )
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
            return Response(
                content=wav,
                media_type="audio/wav",
                headers={
                    "X-SoundForge-Model-Id": "ace-step/ACE-Step-1.5",
                    "X-SoundForge-License-Id": "MIT",
                    "X-SoundForge-Seed": str(used_seed),
                    "X-SoundForge-Duration-Ms": str(dur_ms),
                    "X-SoundForge-Cost-Usd": "0.008",
                },
            )

        @web.post("/embed/audio")
        def embed_audio(req: EmbedReq):
            try:
                wav_bytes = base64.b64decode(req.audio_b64.encode("ascii"))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}") from exc
            try:
                return self._run_embed(wav_bytes, prompt=req.prompt)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

        return web
