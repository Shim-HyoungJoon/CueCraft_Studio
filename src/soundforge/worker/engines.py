"""Commercial-safe AI engines: Stable Audio Open Small (SFX) & ACE-Step 1.5 (BGM)."""

from __future__ import annotations

import gc
import io
import math
import os
import random
import sys
import types
from dataclasses import dataclass

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class EngineOutput:
    """Raw audio bytes and metadata produced by a worker engine."""

    wav_bytes: bytes
    sample_rate: int
    channels: int
    duration_ms: int
    seed: int
    model_id: str
    license_id: str


class StableAudioOpenSmallEngine:
    """Commercial-safe `stabilityai/stable-audio-open-small` engine (under $1M revenue)."""

    model_id = "stabilityai/stable-audio-open-small"
    license_id = "stability-community-1m"

    def __init__(self) -> None:
        self._cached_cpu_model: tuple[object, dict[str, object]] | None = None

    @staticmethod
    def _ensure_k_diffusion_shim() -> None:
        """Avoid image-only k_diffusion import errors (skimage/cleanfid) for pingpong audio."""
        if "k_diffusion" in sys.modules:
            return
        try:
            import k_diffusion  # noqa: F401
        except ImportError:
            sys.modules["k_diffusion"] = types.ModuleType("k_diffusion")

    def generate(
        self,
        *,
        prompt: str,
        duration_sec: float,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> EngineOutput:
        # stable-audio-open-small uses 8-step pingpong distilled cfg_scale=1.0;
        # positive texture steering is already compiled into `prompt`.
        _ = negative_prompt
        from soundforge.core.env import load_dotenv_file

        load_dotenv_file(override=True)
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            raise RuntimeError(
                "HF_TOKEN이 설정되지 않았습니다. "
                "https://huggingface.co/stabilityai/stable-audio-open-small 에서 약관 동의 후 "
                "토큰을 발급받아 .env 파일에 HF_TOKEN=hf_... 로 입력해 주세요."
            )

        self._ensure_k_diffusion_shim()
        try:
            import torch  # type: ignore[import-not-found]
            from einops import rearrange  # type: ignore[import-not-found]
            from huggingface_hub import login  # type: ignore[import-not-found]
            from huggingface_hub.errors import (  # type: ignore[import-not-found]
                GatedRepoError,
                HfHubHTTPError,
            )
            from stable_audio_tools import get_pretrained_model  # type: ignore[import-not-found]
            from stable_audio_tools.inference.generation import (  # type: ignore[import-not-found]
                generate_diffusion_cond,
            )
        except ImportError as exc:
            raise RuntimeError(
                f"워커 ML 패키지(torch, einops, stable-audio-tools)가 설치되지 않았습니다: {exc}"
            ) from exc

        actual_seed = seed if seed is not None else random.randint(1, 2_000_000_000)
        dur = max(0.5, min(float(duration_sec), 11.0))
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )

        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
        try:
            login(token=hf_token, add_to_git_credential=False)
        except Exception:
            pass

        model = None
        keep_cached = device == "cpu"
        try:
            if keep_cached and self._cached_cpu_model is not None:
                model, model_config = self._cached_cpu_model
            else:
                try:
                    model, model_config = get_pretrained_model(self.model_id)
                except GatedRepoError as exc:
                    raise RuntimeError(
                        "Hugging Face Gated 모델 접근 권한 오류(403): "
                        "(1) https://huggingface.co/stabilityai/stable-audio-open-small 에서 "
                        "약관 동의 완료 여부와 (2) 토큰의 'Read' 권한을 확인해 주세요."
                    ) from exc
                except HfHubHTTPError as exc:
                    raise RuntimeError(f"Hugging Face 다운로드 오류: {exc}") from exc
                if device == "cpu":
                    pretransform = getattr(model, "pretransform", None)
                    if pretransform is not None and hasattr(pretransform, "model_half"):
                        pretransform.model_half = False
                    model = model.to(device=device, dtype=torch.float32).eval()
                else:
                    model = model.to(device).eval()
                if keep_cached:
                    self._cached_cpu_model = (model, model_config)

            sr = int(model_config["sample_rate"])
            sample_size = int(model_config["sample_size"])

            conditioning = [{"prompt": prompt, "seconds_total": dur}]
            with torch.inference_mode():
                use_latent_slice = getattr(model, "pretransform", None) is not None
                sampled = generate_diffusion_cond(
                    model,
                    steps=8,
                    cfg_scale=1.0,
                    conditioning=conditioning,
                    sample_size=sample_size,
                    sampler_type="pingpong",
                    seed=actual_seed,
                    device=device,
                    return_latents=use_latent_slice,
                )
                if use_latent_slice:
                    pretransform = model.pretransform
                    ratio = int(getattr(pretransform, "downsampling_ratio", 2048))
                    needed_frames = min(
                        sampled.shape[-1],
                        max(8, int(math.ceil((dur * sr) / ratio)) + 4),
                    )
                    sliced = sampled[:, :, :needed_frames]
                    sliced = sliced.to(next(pretransform.parameters()).dtype)
                    output = pretransform.decode(sliced)
                else:
                    output = sampled

            output = rearrange(output, "b d n -> (b n) d").to(torch.float32).cpu().numpy()
            target_frames = min(output.shape[0], int(round(dur * sr)))
            output = output[:target_frames, :]

            peak = float(np.max(np.abs(output))) if output.size > 0 else 0.0
            ceiling = 10.0 ** (-1.0 / 20.0)
            if peak > ceiling:
                output = (output / peak) * ceiling
            output = np.clip(output, -1.0, 1.0)

            buf = io.BytesIO()
            sf.write(buf, output, sr, format="WAV", subtype="PCM_16")
            channels = 1 if output.ndim == 1 else int(output.shape[1])
            return EngineOutput(
                wav_bytes=buf.getvalue(),
                sample_rate=sr,
                channels=channels,
                duration_ms=int(round((output.shape[0] / sr) * 1000.0)),
                seed=actual_seed,
                model_id=self.model_id,
                license_id=self.license_id,
            )
        finally:
            if not keep_cached and model is not None:
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


class AceStepBgmEngine:
    """MIT commercial-safe `ace-step/ACE-Step-1.5` BGM engine (recommended on NVIDIA GPU/Modal)."""

    model_id = "ace-step/ACE-Step-1.5"
    license_id = "MIT"

    def __init__(self) -> None:
        self._dit_handler: object | None = None
        self._llm_handler: object | None = None

    def generate(
        self,
        *,
        prompt: str,
        duration_sec: float,
        bpm: int | None = None,
        instrumental: bool = True,
        seed: int | None = None,
        lyrics: str = "",
    ) -> EngineOutput:
        import tempfile
        from pathlib import Path

        from soundforge.core.env import load_dotenv_file

        load_dotenv_file(override=True)
        try:
            import torch  # type: ignore[import-not-found]
            from acestep.handler import AceStepHandler  # type: ignore[import-not-found]
            from acestep.inference import (  # type: ignore[import-not-found]
                GenerationConfig,
                GenerationParams,
                generate_music,
            )
            from acestep.llm_inference import LLMHandler  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "ACE-Step 1.5 (`acestep`) 패키지가 현재 워커에 설치되지 않았습니다. "
                "deploy/modal_worker.py로 Modal L4 서버리스 GPU에 배포한 뒤 "
                "워커 URL을 설정 → 워커 설정에 연결해 사용하세요."
            ) from exc

        actual_seed = seed if seed is not None else random.randint(1, 2_000_000_000)
        dur = max(5.0, min(float(duration_sec), 300.0))
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        project_root = os.environ.get("ACESTEP_PROJECT_ROOT", "/cache/acestep")
        ckpt_dir = os.environ.get("ACESTEP_CHECKPOINT_DIR", f"{project_root}/checkpoints")
        dit_cfg = os.environ.get("ACESTEP_DIT_CONFIG", "acestep-v15-turbo")
        lm_model = os.environ.get("ACESTEP_LM_MODEL", "acestep-5Hz-lm-1.7B")

        if self._dit_handler is None:
            dit = AceStepHandler()
            dit_res = dit.initialize_service(
                project_root=project_root,
                config_path=dit_cfg,
                device=device,
            )
            dit_ok = (
                bool(dit_res[1])
                if isinstance(dit_res, tuple) and len(dit_res) >= 2
                else bool(dit_res)
            )
            if not dit_ok:
                dit_msg = (
                    str(dit_res[0])
                    if isinstance(dit_res, tuple) and len(dit_res) >= 1
                    else str(dit_res)
                )
                raise RuntimeError(f"ACE-Step DiT init failed: {dit_msg}")
            self._dit_handler = dit
        if self._llm_handler is None:
            for cand in dict.fromkeys([lm_model, "acestep-5Hz-lm-1.7B", "acestep-5Hz-lm-0.6B"]):
                llm = LLMHandler()
                llm_res = llm.initialize(
                    checkpoint_dir=ckpt_dir,
                    lm_model_path=cand,
                    backend="pt",
                    device=device,
                )
                llm_ok = (
                    bool(llm_res[1])
                    if isinstance(llm_res, tuple) and len(llm_res) >= 2
                    else bool(llm_res)
                )
                if llm_ok:
                    self._llm_handler = llm
                    break

        eff_lyrics = "[Instrumental]" if instrumental else (lyrics or "[Instrumental]")
        params = GenerationParams(
            caption=prompt,
            lyrics=eff_lyrics,
            bpm=bpm,
            duration=int(round(dur)),
            seed=actual_seed,
            thinking=self._llm_handler is not None,
        )
        gen_cfg = GenerationConfig(batch_size=1, audio_format="wav")

        with tempfile.TemporaryDirectory(prefix="soundforge_acestep_") as td:
            result = generate_music(
                dit_handler=self._dit_handler,
                llm_handler=self._llm_handler,
                params=params,
                config=gen_cfg,
                save_dir=td,
            )
            if not getattr(result, "success", False) or not getattr(result, "audios", None):
                raise RuntimeError(
                    f"ACE-Step 1.5 generation failed: {getattr(result, 'error', 'unknown error')}"
                )
            audio_path = Path(result.audios[0]["path"])
            wav_bytes = audio_path.read_bytes()
            info = sf.info(str(audio_path))
            return EngineOutput(
                wav_bytes=wav_bytes,
                sample_rate=int(info.samplerate),
                channels=int(info.channels),
                duration_ms=int(round(info.duration * 1000.0)),
                seed=actual_seed,
                model_id=self.model_id,
                license_id=self.license_id,
            )
