"""Modal Integrated Website Deployment for CueCraft Studio (2-Tier CPU Web + On-Demand L4 GPU).

Architecture (cost-optimized for Modal's $30/month free credit):
  1. `web` (Lightweight CPU container, max_containers=1, scaledown=300s):
     - Serves the CueCraft Studio Web UI, live waveform/3-band EQ, QA, preference learning,
       browser WAV/OGG download, and optional team password lock (`STUDIO_PASSWORD`).
     - Persists `.sound-agent/state.sqlite` & workspace on Modal Volume `cuecraft-studio-data`.
     - Listening, trimming, EQ tweaking, and reviewing NEVER wake the GPU (~$0.01/hr active).
  2. `CueCraftGpuWorker` (On-demand NVIDIA L4 GPU, scaledown=90s):
     - Wakes ONLY when a teammate generates SFX/BGM:
       * SFX / Ambience : stabilityai/stable-audio-open-small
       * BGM / Loops    : ace-step/ACE-Step-1.5 (MIT)
       * Texture Embed  : laion/clap-htsat-unfused (512D)
     - Model weights cached permanently on Modal Volume `cuecraft-model-cache`.

Deploy once (3 commands):
    pip install modal
    modal setup
    modal secret create cuecraft-secrets HF_TOKEN=hf_xxx GEMINI_API_KEY=AIza_xxx \
      STUDIO_PASSWORD=team_pw
    modal deploy deploy/modal_studio.py
"""

from __future__ import annotations

import base64
import dataclasses
import gc
import inspect
import io
import json
import math
import os
import random
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Any

import modal

APP_NAME = "cuecraft-studio"
SECRET_NAME = os.environ.get("CUECRAFT_MODAL_SECRET", "cuecraft-secrets")
GPU_TYPE = os.environ.get("SOUNDFORGE_MODAL_GPU", "L4")
GPU_SCALEDOWN_SEC = int(os.environ.get("SOUNDFORGE_GPU_SCALEDOWN", "45"))
CACHE_MOUNT = "/cache"
DATA_MOUNT = "/data"
REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App(APP_NAME)
model_volume = modal.Volume.from_name("cuecraft-model-cache", create_if_missing=True)
data_volume = modal.Volume.from_name("cuecraft-studio-data", create_if_missing=True)

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "fastapi>=0.115.0",
        "uvicorn>=0.30.0",
        "python-multipart>=0.0.9",
        "httpx>=0.27.0",
        "numpy>=1.26.0",
        "pydantic>=2.7.0",
        "pypdf>=5.0.0",
        "pyyaml>=6.0.1",
        "scipy>=1.13.0",
        "soundfile>=0.12.1",
        "pyloudnorm>=0.1.1",
        "rich>=13.7.0",
        "typer>=0.12.0",
    )
    .env(
        {
            "PYTHONPATH": "/app/src",
            "SOUNDFORGE_HOSTED_MODE": "1",
            "SOUNDFORGE_SQLITE_JOURNAL_MODE": "DELETE",
            "SOUNDFORGE_HOME": f"{DATA_MOUNT}/home",
        }
    )
    .add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libsndfile1")
    .pip_install(
        "numpy>=1.26.0",
        "soundfile>=0.12.1",
        "scipy>=1.13.0",
        "torch>=2.5.0",
        "torchaudio>=2.5.0",
        "torchcodec>=0.2.0",
        "einops>=0.8.0",
        "einops-exts>=0.0.4",
        "transformers>=4.51.0,<4.58.0",
        "diffusers>=0.37.0",
        "accelerate>=1.12.0",
        "safetensors>=0.4.5",
        "huggingface-hub>=0.34.0,<1.0",
        "alias-free-torch>=0.0.6",
        "vector-quantize-pytorch>=1.27.15",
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
    image=gpu_image,
    gpu=GPU_TYPE,
    scaledown_window=GPU_SCALEDOWN_SEC,
    timeout=600,
    volumes={CACHE_MOUNT: model_volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
class CueCraftGpuWorker:
    """On-demand NVIDIA GPU worker invoked exclusively during SFX/BGM generation & CLAP embed."""

    @modal.enter()
    def startup(self) -> None:
        self.sfx_model = None
        self.sfx_model_key: str | None = None
        self.sfx_config = None
        self.ace_dit = None
        self.ace_dit_cfg: str | None = None
        self.ace_dit_failed: set[str] = set()
        self.ace_llm = None
        self.clap_model = None
        self.clap_processor = None
        # Keep real k_diffusion.sampling importable for stable-audio-open-1.0 (dpmpp-3m-sde)
        for img_dep in ("skimage", "cleanfid", "clip", "lpips"):
            if img_dep not in sys.modules:
                try:
                    __import__(img_dep)
                except ImportError:
                    sys.modules[img_dep] = types.ModuleType(img_dep)

    @staticmethod
    def _filter_kwargs(fn: Any, raw_kwargs: dict[str, Any]) -> dict[str, Any]:
        if dataclasses.is_dataclass(fn):
            allowed = {f.name for f in dataclasses.fields(fn)}
            return {k: v for k, v in raw_kwargs.items() if k in allowed and v is not None}
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return {k: v for k, v in raw_kwargs.items() if v is not None}
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return {k: v for k, v in raw_kwargs.items() if v is not None}
        return {k: v for k, v in raw_kwargs.items() if k in params and v is not None}

    @staticmethod
    def _ensure_acestep_submodel(ckpt_dir: Path, model_name: str) -> None:
        target_dir = ckpt_dir / model_name
        if target_dir.is_dir() and any(target_dir.iterdir()):
            return
        try:
            from acestep.model_downloader import download_submodel

            download_submodel(model_name, ckpt_dir)
            if target_dir.is_dir() and any(target_dir.iterdir()):
                model_volume.commit()
                return
        except Exception:
            pass
        try:
            from huggingface_hub import snapshot_download

            target_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=f"ACE-Step/{model_name}",
                local_dir=str(target_dir),
                token=os.environ.get("HF_TOKEN") or None,
            )
            model_volume.commit()
        except Exception:
            pass

    @modal.method()
    def generate_sfx(
        self,
        prompt: str,
        duration_sec: float = 1.5,
        seed: int | None = None,
        model_key: str = "stable_audio_open_small",
        negative_prompt: str | None = None,
    ) -> dict[str, Any]:
        import numpy as np
        import soundfile as sf
        import torch
        from einops import rearrange
        from huggingface_hub import login
        from stable_audio_tools import get_pretrained_model
        from stable_audio_tools.inference.generation import generate_diffusion_cond

        if self.ace_dit is not None or self.ace_llm is not None:
            self.ace_dit = None
            self.ace_dit_cfg = None
            self.ace_llm = None
            gc.collect()
            torch.cuda.empty_cache()

        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if hf_token:
            login(token=hf_token, add_to_git_credential=False)

        use_hq = model_key == "stable_audio_open_1_0"
        hf_id = (
            "stabilityai/stable-audio-open-1.0"
            if use_hq
            else "stabilityai/stable-audio-open-small"
        )
        if self.sfx_model is not None and self.sfx_model_key != model_key:
            del self.sfx_model
            self.sfx_model = None
            self.sfx_model_key = None
            gc.collect()
            torch.cuda.empty_cache()

        if self.sfx_model is None:
            model, cfg = get_pretrained_model(hf_id)
            self.sfx_model = model.to("cuda").eval()
            self.sfx_config = cfg
            self.sfx_model_key = model_key
            model_volume.commit()

        actual_seed = seed if seed is not None else random.randint(1, 2_000_000_000)
        max_dur = 47.0 if use_hq else 11.0
        dur = max(0.5, min(float(duration_sec), max_dur))
        sr = int(self.sfx_config["sample_rate"])
        sample_size = int(self.sfx_config["sample_size"])

        with torch.inference_mode():
            if use_hq:
                neg_text = (negative_prompt or "").strip() or (
                    "low quality, muffled, distorted, clipping, harsh noise, digital artifact"
                )
                gen_kw = self._filter_kwargs(
                    generate_diffusion_cond,
                    {
                        "steps": 50,
                        "cfg_scale": 7.0,
                        "conditioning": [
                            {"prompt": prompt, "seconds_start": 0, "seconds_total": dur}
                        ],
                        "negative_conditioning": [
                            {"prompt": neg_text, "seconds_start": 0, "seconds_total": dur}
                        ],
                        "sample_size": sample_size,
                        "sigma_min": 0.3,
                        "sigma_max": 500.0,
                        "sampler_type": "dpmpp-3m-sde",
                        "seed": actual_seed,
                        "device": "cuda",
                    },
                )
                output = generate_diffusion_cond(self.sfx_model, **gen_kw)
            else:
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
        audio = np.nan_to_num(
            audio[: min(audio.shape[0], int(round(dur * sr))), :],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if audio.shape[0] >= 64:
            dc = np.mean(audio, axis=0, keepdims=True)
            if float(np.max(np.abs(dc))) > 1e-4:
                audio = audio - dc
        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        ceiling = 10.0 ** (-1.0 / 20.0)
        if peak > ceiling and peak > 1e-12:
            audio = (audio / peak) * ceiling
        audio = np.clip(audio, -0.995, 0.995)

        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV", subtype="PCM_24" if use_hq else "PCM_16")
        dur_ms = int(round((audio.shape[0] / sr) * 1000.0))
        torch.cuda.empty_cache()
        return {
            "wav_bytes": buf.getvalue(),
            "seed": actual_seed,
            "duration_ms": dur_ms,
            "model_id": hf_id,
            "license_id": "stability-community-1m",
            "cost_usd": "0.0",
        }

    def _generate_bgm_impl(
        self,
        *,
        prompt: str,
        duration_sec: float = 36.0,
        batch_size: int = 1,
        bpm: int | None = None,
        instrumental: bool = True,
        seed: int | None = None,
        lyrics: str = "",
        negative_prompt: str | None = None,
        quality_mode: str = "ultra",
        task_type: str = "text2music",
        reference_audio_b64: str | None = None,
        src_audio_b64: str | None = None,
        audio_cover_strength: float = 0.72,
        repainting_start: float | None = None,
        repainting_end: float | None = None,
        include_clap: bool = False,
    ) -> list[dict[str, Any]]:
        import numpy as np
        import soundfile as sf
        import torch

        if "/opt/ACE-Step-1.5" not in sys.path:
            sys.path.insert(0, "/opt/ACE-Step-1.5")
        from acestep.handler import AceStepHandler
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        from acestep.llm_inference import LLMHandler

        if self.sfx_model is not None:
            del self.sfx_model
            self.sfx_model = None
            self.sfx_model_key = None
            gc.collect()
            torch.cuda.empty_cache()

        project_root = os.environ["ACESTEP_PROJECT_ROOT"]
        ckpt_dir = Path(os.environ["ACESTEP_CHECKPOINT_DIR"])
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        eff_qmode = quality_mode if quality_mode in ("ultra", "high", "fast") else "ultra"
        eff_task = task_type if task_type in ("text2music", "cover", "repaint") else "text2music"
        eff_batch = max(1, min(4, int(batch_size)))
        dit_chains = {
            "ultra": ("acestep-v15-xl-sft", "acestep-v15-sft", "acestep-v15-turbo"),
            "high": ("acestep-v15-sft", "acestep-v15-turbo"),
            "fast": ("acestep-v15-xl-turbo", "acestep-v15-turbo"),
        }
        env_dit = os.environ.get("ACESTEP_DIT_CONFIG", "").strip()
        dit_candidates = list(
            dict.fromkeys(([env_dit] if env_dit else []) + list(dit_chains[eff_qmode]))
        )

        # Hot-swap DiT checkpoint cleanly when user switches between quality tiers
        preferred_dit = next(
            (c for c in dit_candidates if c not in self.ace_dit_failed), dit_candidates[-1]
        )
        if self.ace_dit is not None and self.ace_dit_cfg != preferred_dit:
            del self.ace_dit
            self.ace_dit = None
            self.ace_dit_cfg = None
            gc.collect()
            torch.cuda.empty_cache()

        if self.ace_dit is None:
            last_dit_err = "unknown error"
            for cand in dit_candidates:
                if cand in self.ace_dit_failed and cand != dit_candidates[-1]:
                    continue
                self._ensure_acestep_submodel(ckpt_dir, cand)
                dit = AceStepHandler()
                init_kw = self._filter_kwargs(
                    dit.initialize_service,
                    {
                        "project_root": project_root,
                        "config_path": cand,
                        "device": "cuda",
                        "use_flash_attention": True,
                        "offload_to_cpu": True,
                        "offload_dit_to_cpu": False,
                    },
                )
                try:
                    dit_res = dit.initialize_service(**init_kw)
                except Exception as exc:
                    self.ace_dit_failed.add(cand)
                    last_dit_err = f"{cand}: {exc}"
                    continue
                dit_ok = (
                    bool(dit_res[1])
                    if isinstance(dit_res, tuple) and len(dit_res) >= 2
                    else bool(dit_res)
                )
                if dit_ok:
                    self.ace_dit = dit
                    self.ace_dit_cfg = cand
                    model_volume.commit()
                    break
                self.ace_dit_failed.add(cand)
                last_dit_err = (
                    f"{cand}: {dit_res[0]}"
                    if isinstance(dit_res, tuple) and len(dit_res) >= 1
                    else f"{cand}: {dit_res}"
                )
            if self.ace_dit is None:
                raise RuntimeError(f"ACE-Step DiT init failed ({eff_qmode}): {last_dit_err}")

        if self.ace_llm is None and eff_task == "text2music":
            lm_candidates = [
                os.environ.get("ACESTEP_LM_MODEL", "").strip() or "acestep-5Hz-lm-1.7B",
                "acestep-5Hz-lm-1.7B",
                "acestep-5Hz-lm-0.6B",
            ]
            last_lm_msg = ""
            for lm_name in dict.fromkeys(c for c in lm_candidates if c):
                self._ensure_acestep_submodel(ckpt_dir, lm_name)
                for lm_backend in ("vllm", "pt"):
                    llm = LLMHandler()
                    lm_kw = self._filter_kwargs(
                        llm.initialize,
                        {
                            "checkpoint_dir": str(ckpt_dir),
                            "lm_model_path": lm_name,
                            "backend": lm_backend,
                            "device": "cuda",
                            "offload_to_cpu": True,
                        },
                    )
                    try:
                        llm_res = llm.initialize(**lm_kw)
                    except Exception as exc:
                        last_lm_msg = f"{lm_name}({lm_backend}): {exc}"
                        continue
                    llm_ok = (
                        bool(llm_res[1])
                        if isinstance(llm_res, tuple) and len(llm_res) >= 2
                        else bool(llm_res)
                    )
                    if llm_ok:
                        self.ace_llm = llm
                        model_volume.commit()
                        break
                    last_lm_msg = (
                        str(llm_res[0])
                        if isinstance(llm_res, tuple) and len(llm_res) >= 1
                        else str(llm_res)
                    )
                if self.ace_llm is not None:
                    break
            if self.ace_llm is None and last_lm_msg:
                print(f"[ACE-Step] 5Hz LM unavailable, continuing DiT-only: {last_lm_msg}")

        active_dit = self.ace_dit_cfg or "acestep-v15-turbo"
        is_turbo = "turbo" in active_dit.lower()
        steps = 8 if is_turbo else (50 if eff_qmode == "ultra" else 45)
        cfg_scale = 1.0 if is_turbo else 7.0
        lm_cfg = 2.5 if eff_qmode == "ultra" else (2.2 if eff_qmode == "high" else 2.0)
        default_neg = (
            "low quality, muddy mix, harsh distorted highs, digital artifacts, clipping, "
            "mono, lo-fi hiss, muffled, thin tinny sound, vocals, singing, speech"
        )
        eff_neg = (negative_prompt or "").strip() or default_neg
        use_thinking = self.ace_llm is not None and eff_task == "text2music"

        base_seed = seed if seed is not None else random.randint(1, 2_000_000_000)
        dur = max(5.0, min(float(duration_sec), 300.0))

        outputs: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="modal_acestep_") as td:
            td_path = Path(td)
            ref_path: str | None = None
            src_path: str | None = None
            if reference_audio_b64:
                rp = td_path / "reference.wav"
                rp.write_bytes(base64.b64decode(reference_audio_b64.encode("ascii")))
                ref_path = str(rp)
            if src_audio_b64:
                sp = td_path / "source.wav"
                sp.write_bytes(base64.b64decode(src_audio_b64.encode("ascii")))
                src_path = str(sp)

            max_chunk = 2 if ("xl" in active_dit.lower() or eff_batch > 2) else eff_batch
            done = 0
            while done < eff_batch:
                chunk_n = min(max_chunk, eff_batch - done)
                chunk_seeds = [base_seed + done + i for i in range(chunk_n)]
                raw_params = {
                    "task_type": eff_task,
                    "caption": prompt,
                    "lyrics": "[Instrumental]" if instrumental else (lyrics or "[Instrumental]"),
                    "bpm": bpm,
                    "duration": float(dur),
                    "seed": chunk_seeds[0],
                    "inference_steps": steps,
                    "guidance_scale": cfg_scale,
                    "shift": 3.0,
                    "infer_method": "ode",
                    "thinking": use_thinking,
                    "use_cot_caption": use_thinking,
                    "use_cot_metas": False,
                    "use_cot_language": use_thinking and (not instrumental),
                    "lm_cfg_scale": lm_cfg,
                    "lm_negative_prompt": eff_neg,
                    "enable_normalization": True,
                    "normalization_db": -1.5,
                    "reference_audio": ref_path,
                    "src_audio": src_path,
                    "audio_cover_strength": (
                        float(np.clip(audio_cover_strength, 0.05, 1.0))
                        if eff_task == "cover" and src_path is not None
                        else None
                    ),
                    "repainting_start": (
                        float(repainting_start)
                        if eff_task == "repaint" and repainting_start is not None
                        else None
                    ),
                    "repainting_end": (
                        float(repainting_end)
                        if eff_task == "repaint" and repainting_end is not None
                        else None
                    ),
                }
                params = GenerationParams(**self._filter_kwargs(GenerationParams, raw_params))
                raw_cfg = {
                    "batch_size": chunk_n,
                    "audio_format": "wav",
                    "use_random_seed": False,
                    "seeds": chunk_seeds,
                }
                gen_cfg = GenerationConfig(**self._filter_kwargs(GenerationConfig, raw_cfg))
                chunk_dir = td_path / f"chunk_{done}"
                chunk_dir.mkdir(parents=True, exist_ok=True)
                result = generate_music(
                    dit_handler=self.ace_dit,
                    llm_handler=self.ace_llm if use_thinking else None,
                    params=params,
                    config=gen_cfg,
                    save_dir=str(chunk_dir),
                )
                if not getattr(result, "success", False) or not getattr(result, "audios", None):
                    raise RuntimeError(
                        f"ACE-Step 1.5 failed: {getattr(result, 'error', 'unknown')}"
                    )
                for idx_in_chunk, audio_item in enumerate(result.audios[:chunk_n]):
                    audio_path = Path(audio_item["path"])
                    samples, sr = sf.read(str(audio_path), dtype="float64", always_2d=True)
                    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
                    if samples.shape[0] >= 64:
                        dc = np.mean(samples, axis=0, keepdims=True)
                        if float(np.max(np.abs(dc))) > 1e-4:
                            samples = samples - dc
                    peak = float(np.max(np.abs(samples))) if samples.size > 0 else 0.0
                    ceiling = 10.0 ** (-1.0 / 20.0)
                    if peak > ceiling and peak > 1e-12:
                        samples = samples * (ceiling / peak)
                    samples = np.clip(samples, -0.995, 0.995)

                    buf = io.BytesIO()
                    sf.write(buf, samples, int(sr), format="WAV", subtype="PCM_24")
                    wav_bytes = buf.getvalue()
                    dur_ms = int(round((samples.shape[0] / float(sr)) * 1000.0)) if sr > 0 else 0
                    clap_obj: dict[str, Any] | None = None
                    if include_clap:
                        try:
                            clap_obj = self._embed_audio_impl(wav_bytes, prompt=prompt)
                        except Exception:
                            clap_obj = None
                    outputs.append(
                        {
                            "wav_bytes": wav_bytes,
                            "seed": chunk_seeds[min(idx_in_chunk, len(chunk_seeds) - 1)],
                            "duration_ms": dur_ms,
                            "model_id": f"ace-step/ACE-Step-1.5 ({active_dit})",
                            "license_id": "MIT",
                            "dit_config": active_dit,
                            "quality_mode": eff_qmode,
                            "cost_usd": "0.0",
                            "clap_embedding": clap_obj,
                        }
                    )
                done += chunk_n

        torch.cuda.empty_cache()
        return outputs

    @modal.method()
    def generate_bgm(
        self,
        prompt: str,
        duration_sec: float = 36.0,
        bpm: int | None = None,
        instrumental: bool = True,
        seed: int | None = None,
        lyrics: str = "",
        negative_prompt: str | None = None,
        quality_mode: str = "ultra",
        task_type: str = "text2music",
        reference_audio_b64: str | None = None,
        src_audio_b64: str | None = None,
        audio_cover_strength: float = 0.72,
        repainting_start: float | None = None,
        repainting_end: float | None = None,
    ) -> dict[str, Any]:
        return self._generate_bgm_impl(
            prompt=prompt,
            duration_sec=duration_sec,
            batch_size=1,
            bpm=bpm,
            instrumental=instrumental,
            seed=seed,
            lyrics=lyrics,
            negative_prompt=negative_prompt,
            quality_mode=quality_mode,
            task_type=task_type,
            reference_audio_b64=reference_audio_b64,
            src_audio_b64=src_audio_b64,
            audio_cover_strength=audio_cover_strength,
            repainting_start=repainting_start,
            repainting_end=repainting_end,
            include_clap=False,
        )[0]

    @modal.method()
    def generate_bgm_batch(
        self,
        prompt: str,
        duration_sec: float = 36.0,
        batch_size: int = 2,
        bpm: int | None = None,
        instrumental: bool = True,
        seed: int | None = None,
        lyrics: str = "",
        negative_prompt: str | None = None,
        quality_mode: str = "ultra",
        task_type: str = "text2music",
        reference_audio_b64: str | None = None,
        src_audio_b64: str | None = None,
        audio_cover_strength: float = 0.72,
        repainting_start: float | None = None,
        repainting_end: float | None = None,
        include_clap: bool = False,
    ) -> list[dict[str, Any]]:
        return self._generate_bgm_impl(
            prompt=prompt,
            duration_sec=duration_sec,
            batch_size=batch_size,
            bpm=bpm,
            instrumental=instrumental,
            seed=seed,
            lyrics=lyrics,
            negative_prompt=negative_prompt,
            quality_mode=quality_mode,
            task_type=task_type,
            reference_audio_b64=reference_audio_b64,
            src_audio_b64=src_audio_b64,
            audio_cover_strength=audio_cover_strength,
            repainting_start=repainting_start,
            repainting_end=repainting_end,
            include_clap=include_clap,
        )

    def _embed_audio_impl(self, wav_bytes: bytes, prompt: str | None = None) -> dict[str, Any]:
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

    @modal.method()
    def embed_audio(self, wav_bytes: bytes, prompt: str | None = None) -> dict[str, Any]:
        return self._embed_audio_impl(wav_bytes, prompt=prompt)


def _build_modal_gpu_client(gpu_worker: Any) -> Any:
    """In-process httpx.Client that dispatches worker HTTP calls directly to Modal GPU `.remote()`.

    Critically, `GET /health` and `GET /capabilities` respond immediately on CPU without waking
    the L4 GPU container, so browsing/listening/EQ editing costs zero GPU credits.
    """
    import httpx

    class _ModalGpuTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if request.method == "GET" and path == "/health":
                return httpx.Response(
                    200,
                    json={
                        "status": "ok",
                        "gpu": f"NVIDIA {GPU_TYPE} (Modal On-Demand)",
                        "capabilities": [
                            "generate_sfx",
                            "generate_bgm",
                            "generate_bgm_batch",
                            "embed_audio",
                        ],
                        "sfx_models": ["stable_audio_open_small", "stable_audio_open_1_0"],
                        "bgm_models": ["ace_step_1_5"],
                        "ready_sfx_models": ["stable_audio_open_small", "stable_audio_open_1_0"],
                        "ready_bgm_models": ["ace_step_1_5"],
                        "embedding_models": ["clap_htsat_512d"],
                    },
                    request=request,
                )

            if request.method == "GET" and path == "/capabilities":
                return httpx.Response(
                    200,
                    json={
                        "stable_audio_open_small": {
                            "provider_id": "remote_worker",
                            "model_id": "stabilityai/stable-audio-open-small",
                            "modalities": ["sfx", "ambience"],
                            "max_duration_sec": 11.0,
                            "license_id": "stability-community-1m",
                            "commercial_cleared": True,
                        },
                        "stable_audio_open_1_0": {
                            "provider_id": "remote_worker",
                            "model_id": "stabilityai/stable-audio-open-1.0",
                            "modalities": ["sfx", "ambience"],
                            "max_duration_sec": 47.0,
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
                    },
                    request=request,
                )

            try:
                payload = json.loads(request.content.decode("utf-8")) if request.content else {}
            except Exception as exc:
                return httpx.Response(
                    400, json={"detail": f"Invalid JSON payload: {exc}"}, request=request
                )

            try:
                if request.method == "POST" and path == "/generate/sfx":
                    out = gpu_worker.generate_sfx.remote(
                        prompt=str(payload.get("prompt") or ""),
                        duration_sec=float(payload.get("duration_sec") or 1.5),
                        seed=payload.get("seed"),
                        model_key=str(payload.get("model_key") or "stable_audio_open_small"),
                        negative_prompt=payload.get("negative_prompt"),
                    )
                    return httpx.Response(
                        200,
                        content=out["wav_bytes"],
                        headers={
                            "Content-Type": "audio/wav",
                            "X-SoundForge-Model-Id": str(out["model_id"]),
                            "X-SoundForge-License-Id": str(out["license_id"]),
                            "X-SoundForge-Seed": str(out["seed"]),
                            "X-SoundForge-Duration-Ms": str(out["duration_ms"]),
                            "X-SoundForge-Cost-Usd": str(out.get("cost_usd", "0.0")),
                        },
                        request=request,
                    )

                if request.method == "POST" and path == "/generate/bgm":
                    out = gpu_worker.generate_bgm.remote(
                        prompt=str(payload.get("prompt") or ""),
                        duration_sec=float(payload.get("duration_sec") or 36.0),
                        bpm=payload.get("bpm"),
                        instrumental=bool(payload.get("instrumental", True)),
                        seed=payload.get("seed"),
                        lyrics=str(payload.get("lyrics") or ""),
                        negative_prompt=payload.get("negative_prompt"),
                        quality_mode=str(payload.get("quality_mode") or "ultra"),
                        task_type=str(payload.get("task_type") or "text2music"),
                        reference_audio_b64=payload.get("reference_audio_b64"),
                        src_audio_b64=payload.get("src_audio_b64"),
                        audio_cover_strength=float(payload.get("audio_cover_strength") or 0.72),
                        repainting_start=payload.get("repainting_start"),
                        repainting_end=payload.get("repainting_end"),
                    )
                    return httpx.Response(
                        200,
                        content=out["wav_bytes"],
                        headers={
                            "Content-Type": "audio/wav",
                            "X-SoundForge-Model-Id": str(out["model_id"]),
                            "X-SoundForge-License-Id": str(out["license_id"]),
                            "X-SoundForge-Seed": str(out["seed"]),
                            "X-SoundForge-Duration-Ms": str(out["duration_ms"]),
                            "X-SoundForge-Dit-Config": str(out.get("dit_config", "")),
                            "X-SoundForge-Quality-Mode": str(out.get("quality_mode", "ultra")),
                            "X-SoundForge-Cost-Usd": str(out.get("cost_usd", "0.0")),
                        },
                        request=request,
                    )

                if request.method == "POST" and path == "/generate/bgm/batch":
                    outs = gpu_worker.generate_bgm_batch.remote(
                        prompt=str(payload.get("prompt") or ""),
                        duration_sec=float(payload.get("duration_sec") or 36.0),
                        batch_size=int(payload.get("batch_size") or 2),
                        bpm=payload.get("bpm"),
                        instrumental=bool(payload.get("instrumental", True)),
                        seed=payload.get("seed"),
                        lyrics=str(payload.get("lyrics") or ""),
                        negative_prompt=payload.get("negative_prompt"),
                        quality_mode=str(payload.get("quality_mode") or "ultra"),
                        task_type=str(payload.get("task_type") or "text2music"),
                        reference_audio_b64=payload.get("reference_audio_b64"),
                        src_audio_b64=payload.get("src_audio_b64"),
                        audio_cover_strength=float(payload.get("audio_cover_strength") or 0.72),
                        repainting_start=payload.get("repainting_start"),
                        repainting_end=payload.get("repainting_end"),
                        include_clap=bool(payload.get("include_clap", False)),
                    )
                    items = [
                        {
                            "audio_b64": base64.b64encode(o["wav_bytes"]).decode("ascii"),
                            "seed": o["seed"],
                            "duration_ms": o["duration_ms"],
                            "model_id": str(o["model_id"]),
                            "license_id": str(o["license_id"]),
                            "dit_config": str(o.get("dit_config", "")),
                            "quality_mode": str(o.get("quality_mode", "ultra")),
                            "cost_usd": float(o.get("cost_usd", "0.0")),
                            "clap_embedding": o.get("clap_embedding"),
                        }
                        for o in outs
                    ]
                    return httpx.Response(200, json={"items": items}, request=request)

                if request.method == "POST" and path == "/embed/audio":
                    wav_bytes = base64.b64decode(str(payload["audio_b64"]).encode("ascii"))
                    out = gpu_worker.embed_audio.remote(wav_bytes, prompt=payload.get("prompt"))
                    return httpx.Response(200, json=out, request=request)

                return httpx.Response(
                    404, json={"detail": f"Unknown path: {path}"}, request=request
                )
            except Exception as exc:
                return httpx.Response(
                    500,
                    json={"detail": f"Modal GPU error ({type(exc).__name__}): {exc}"},
                    request=request,
                )

    return httpx.Client(transport=_ModalGpuTransport(), base_url="http://modal-gpu.internal")


@app.function(
    image=web_image,
    cpu=1.0,
    memory=1024,
    max_containers=1,
    scaledown_window=300,
    timeout=600,
    volumes={DATA_MOUNT: data_volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def web():
    """CueCraft Studio HTTPS website entrypoint (CPU-hosted UI + on-demand Modal L4 GPU)."""
    data_volume.reload()

    project_root = Path(DATA_MOUNT) / "project"
    project_root.mkdir(parents=True, exist_ok=True)
    users_root = Path(DATA_MOUNT) / "users"
    users_root.mkdir(parents=True, exist_ok=True)
    Path(os.environ["SOUNDFORGE_HOME"]).mkdir(parents=True, exist_ok=True)

    from soundforge.core.service import SoundForgeService
    from soundforge.web.server import create_web_app

    commit_lock = threading.Lock()
    commit_timer_lock = threading.Lock()
    pending_timer: list[threading.Timer | None] = [None]

    def _commit_now() -> None:
        with commit_lock:
            try:
                data_volume.commit()
            except Exception:
                pass

    def _safe_commit() -> None:
        """Debounced background Modal Volume commit (1.5s coalesce) to keep UI responsive."""
        with commit_timer_lock:
            if pending_timer[0] is not None:
                pending_timer[0].cancel()
            t = threading.Timer(1.5, _commit_now)
            t.daemon = True
            pending_timer[0] = t
            t.start()

    def _configure_modal_worker(target_root: Path) -> None:
        svc = SoundForgeService.open(target_root)
        svc.update_worker_config(
            mode="remote",
            worker_url="http://modal-gpu.internal",
            sfx_provider="stable_audio_open_small",
            bgm_provider="ace_step_1_5",
        )

    if not (project_root / ".sound-agent" / "state.sqlite").is_file():
        SoundForgeService.init_project(
            project_root,
            project_name="CueCraft Team Studio",
            default_preset="unity_3d_sfx",
        )

    _configure_modal_worker(project_root)
    _commit_now()

    def _init_user_workspace(user_root: Path, _username: str) -> None:
        _configure_modal_worker(user_root)

    gpu_client = _build_modal_gpu_client(CueCraftGpuWorker())
    return create_web_app(
        project_root,
        worker_http_client=gpu_client,
        hosted_mode=True,
        on_state_mutated=_safe_commit,
        multi_user_root=users_root,
        on_init_user_workspace=_init_user_workspace,
    )
