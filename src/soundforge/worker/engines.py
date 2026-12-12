"""Commercial-safe AI engines: Stable Audio Open Small (SFX) & ACE-Step 1.5 (BGM)."""

from __future__ import annotations

import base64
import dataclasses
import gc
import inspect
import io
import math
import os
import random
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    dit_config: str = ""
    quality_mode: str = ""


BGM_QUALITY_DIT_CHAINS: dict[str, tuple[str, ...]] = {
    "ultra": ("acestep-v15-xl-sft", "acestep-v15-sft", "acestep-v15-turbo"),
    "high": ("acestep-v15-sft", "acestep-v15-turbo"),
    "fast": ("acestep-v15-xl-turbo", "acestep-v15-turbo"),
}

DEFAULT_BGM_NEGATIVE_PROMPT = (
    "low quality, muddy mix, harsh distorted highs, digital artifacts, clipping, "
    "mono, lo-fi hiss, muffled, thin tinny sound, vocals, singing, speech"
)


def _filter_callable_kwargs(fn: Any, raw_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only keyword arguments supported by `fn` (or dataclass fields)."""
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


def _ensure_acestep_submodel(ckpt_dir: Path, model_name: str) -> None:
    """Ensure requested ACE-Step 1.5 submodel checkpoint exists locally before init."""
    target_dir = ckpt_dir / model_name
    if target_dir.is_dir() and any(target_dir.iterdir()):
        return
    try:
        from acestep.model_downloader import download_submodel  # type: ignore[import-not-found]

        download_submodel(model_name, ckpt_dir)
        if target_dir.is_dir() and any(target_dir.iterdir()):
            return
    except Exception:
        pass
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        target_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=f"ACE-Step/{model_name}",
            local_dir=str(target_dir),
            token=os.environ.get("HF_TOKEN") or None,
        )
    except Exception:
        # Leave error handling to initialize_service + fallback chain
        pass


def _sanitize_bgm_wav_24bit(
    audio_path: Path, *, ceiling_dbfs: float = -1.0
) -> tuple[bytes, int, int, int]:
    """Sanitize raw BGM WAV (NaN/DC removal + peak headroom guard) as lossless 24-bit WAV."""
    samples, sr = sf.read(str(audio_path), dtype="float64", always_2d=True)
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    if samples.shape[0] >= 64:
        dc = np.mean(samples, axis=0, keepdims=True)
        if float(np.max(np.abs(dc))) > 1e-4:
            samples = samples - dc
    peak = float(np.max(np.abs(samples))) if samples.size > 0 else 0.0
    ceiling_lin = 10.0 ** (ceiling_dbfs / 20.0)
    if peak > ceiling_lin and peak > 1e-12:
        samples = samples * (ceiling_lin / peak)
    samples = np.clip(samples, -0.995, 0.995)

    buf = io.BytesIO()
    sf.write(buf, samples, int(sr), format="WAV", subtype="PCM_24")
    dur_ms = int(round((samples.shape[0] / float(sr)) * 1000.0)) if sr > 0 else 0
    return buf.getvalue(), int(sr), int(samples.shape[1]), dur_ms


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


def _ensure_k_diffusion_for_sampling(*, need_real_sampler: bool = False) -> None:
    """Keep real `k_diffusion.sampling` working while shimming image-only deps if absent."""
    if need_real_sampler:
        # Remove any empty placeholder shim so real k_diffusion.sampling can be imported
        existing = sys.modules.get("k_diffusion")
        if existing is not None and not hasattr(existing, "sampling"):
            sys.modules.pop("k_diffusion", None)
        for img_dep in ("skimage", "cleanfid", "clip", "lpips"):
            if img_dep not in sys.modules:
                try:
                    __import__(img_dep)
                except ImportError:
                    sys.modules[img_dep] = types.ModuleType(img_dep)
        return
    if "k_diffusion" in sys.modules:
        return
    try:
        import k_diffusion  # noqa: F401
    except ImportError:
        sys.modules["k_diffusion"] = types.ModuleType("k_diffusion")


class StableAudioOpen10Engine:
    """High-fidelity 1.06B `stable-audio-open-1.0` studio SFX/Ambience engine (<=47s)."""

    model_id = "stabilityai/stable-audio-open-1.0"
    license_id = "stability-community-1m"

    def __init__(self) -> None:
        self._cached_cpu_model: tuple[object, dict[str, object]] | None = None

    def generate(
        self,
        *,
        prompt: str,
        duration_sec: float,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> EngineOutput:
        from soundforge.core.env import load_dotenv_file

        load_dotenv_file(override=True)
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            raise RuntimeError(
                "HF_TOKEN이 설정되지 않았습니다. "
                "https://huggingface.co/stabilityai/stable-audio-open-1.0 에서 약관 동의 후 "
                "토큰을 .env 파일에 HF_TOKEN=hf_... 로 입력해 주세요."
            )

        _ensure_k_diffusion_for_sampling(need_real_sampler=True)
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
        dur = max(0.5, min(float(duration_sec), 47.0))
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
                        "https://huggingface.co/stabilityai/stable-audio-open-1.0 에서 "
                        "약관 동의 완료 여부와 토큰의 'Read' 권한을 확인해 주세요."
                    ) from exc
                except HfHubHTTPError as exc:
                    raise RuntimeError(f"Hugging Face 다운로드 오류: {exc}") from exc
                if device == "cpu":
                    model = model.to(device=device, dtype=torch.float32).eval()
                else:
                    model = model.to(device).eval()
                if keep_cached:
                    self._cached_cpu_model = (model, model_config)

            sr = int(model_config["sample_rate"])
            sample_size = int(model_config["sample_size"])
            conditioning = [{"prompt": prompt, "seconds_start": 0, "seconds_total": dur}]
            neg_text = (negative_prompt or "").strip() or (
                "low quality, muffled, distorted, clipping, harsh noise, digital artifact"
            )
            neg_cond = [{"prompt": neg_text, "seconds_start": 0, "seconds_total": dur}]

            with torch.inference_mode():
                gen_kw = _filter_callable_kwargs(
                    generate_diffusion_cond,
                    {
                        "steps": 50,
                        "cfg_scale": 7.0,
                        "conditioning": conditioning,
                        "negative_conditioning": neg_cond,
                        "sample_size": sample_size,
                        "sigma_min": 0.3,
                        "sigma_max": 500.0,
                        "sampler_type": "dpmpp-3m-sde",
                        "seed": actual_seed,
                        "device": device,
                    },
                )
                output = generate_diffusion_cond(model, **gen_kw)

            output = rearrange(output, "b d n -> (b n) d").to(torch.float32).cpu().numpy()
            target_frames = min(output.shape[0], int(round(dur * sr)))
            output = np.nan_to_num(output[:target_frames, :], nan=0.0, posinf=0.0, neginf=0.0)
            if output.shape[0] >= 64:
                dc = np.mean(output, axis=0, keepdims=True)
                if float(np.max(np.abs(dc))) > 1e-4:
                    output = output - dc
            peak = float(np.max(np.abs(output))) if output.size > 0 else 0.0
            ceiling = 10.0 ** (-1.0 / 20.0)
            if peak > ceiling and peak > 1e-12:
                output = (output / peak) * ceiling
            output = np.clip(output, -0.995, 0.995)

            buf = io.BytesIO()
            sf.write(buf, output, sr, format="WAV", subtype="PCM_24")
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
    """MIT commercial-safe `ace-step/ACE-Step-1.5` BGM engine with XL-SFT studio quality modes."""

    model_id = "ace-step/ACE-Step-1.5"
    license_id = "MIT"

    def __init__(self) -> None:
        self._dit_handler: object | None = None
        self._loaded_dit_cfg: str | None = None
        self._failed_dit_cfgs: set[str] = set()
        self._llm_handler: object | None = None

    def _load_dit_for_mode(
        self,
        *,
        quality_mode: str,
        project_root: str,
        ckpt_dir: Path,
        device: str,
        torch_mod: Any,
        handler_cls: Any,
    ) -> str:
        env_override = os.environ.get("ACESTEP_DIT_CONFIG", "").strip()
        base_chain = BGM_QUALITY_DIT_CHAINS.get(quality_mode, BGM_QUALITY_DIT_CHAINS["ultra"])
        candidates = list(
            dict.fromkeys(([env_override] if env_override else []) + list(base_chain))
        )
        preferred = next((c for c in candidates if c not in self._failed_dit_cfgs), candidates[-1])

        if self._dit_handler is not None and self._loaded_dit_cfg == preferred:
            return self._loaded_dit_cfg

        if self._dit_handler is not None:
            # Unload previous checkpoint cleanly before switching quality tiers
            del self._dit_handler
            self._dit_handler = None
            self._loaded_dit_cfg = None
            gc.collect()
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

        last_err = "unknown initialization error"
        for cand in candidates:
            if cand in self._failed_dit_cfgs and cand != candidates[-1]:
                continue
            _ensure_acestep_submodel(ckpt_dir, cand)
            dit = handler_cls()
            init_kwargs = _filter_callable_kwargs(
                dit.initialize_service,
                {
                    "project_root": project_root,
                    "config_path": cand,
                    "device": device,
                    "use_flash_attention": device == "cuda",
                    "offload_to_cpu": device == "cuda",
                    "offload_dit_to_cpu": False,
                },
            )
            try:
                dit_res = dit.initialize_service(**init_kwargs)
            except Exception as exc:
                self._failed_dit_cfgs.add(cand)
                last_err = f"{cand}: {exc}"
                continue
            dit_ok = (
                bool(dit_res[1])
                if isinstance(dit_res, tuple) and len(dit_res) >= 2
                else bool(dit_res)
            )
            if dit_ok:
                self._dit_handler = dit
                self._loaded_dit_cfg = cand
                return cand
            self._failed_dit_cfgs.add(cand)
            last_err = (
                f"{cand}: {dit_res[0]}"
                if isinstance(dit_res, tuple) and len(dit_res) >= 1
                else f"{cand}: {dit_res}"
            )
        raise RuntimeError(f"ACE-Step DiT init failed ({quality_mode}): {last_err}")

    def generate_batch(
        self,
        *,
        prompt: str,
        duration_sec: float,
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
    ) -> list[EngineOutput]:
        import tempfile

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

        eff_qmode = quality_mode if quality_mode in ("ultra", "high", "fast") else "ultra"
        eff_task = task_type if task_type in ("text2music", "cover", "repaint") else "text2music"
        eff_batch = max(1, min(4, int(batch_size)))
        base_seed = seed if seed is not None else random.randint(1, 2_000_000_000)
        dur = max(5.0, min(float(duration_sec), 300.0))
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        project_root = os.environ.get("ACESTEP_PROJECT_ROOT", "/cache/acestep")
        ckpt_dir = Path(os.environ.get("ACESTEP_CHECKPOINT_DIR", f"{project_root}/checkpoints"))
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        lm_model = os.environ.get("ACESTEP_LM_MODEL", "acestep-5Hz-lm-1.7B").strip()

        active_dit = self._load_dit_for_mode(
            quality_mode=eff_qmode,
            project_root=project_root,
            ckpt_dir=ckpt_dir,
            device=device,
            torch_mod=torch,
            handler_cls=AceStepHandler,
        )

        if self._llm_handler is None and eff_task == "text2music":
            for cand in dict.fromkeys([lm_model, "acestep-5Hz-lm-1.7B", "acestep-5Hz-lm-0.6B"]):
                if not cand:
                    continue
                _ensure_acestep_submodel(ckpt_dir, cand)
                for lm_backend in ("vllm", "pt") if device == "cuda" else ("pt",):
                    llm = LLMHandler()
                    lm_kwargs = _filter_callable_kwargs(
                        llm.initialize,
                        {
                            "checkpoint_dir": str(ckpt_dir),
                            "lm_model_path": cand,
                            "backend": lm_backend,
                            "device": device,
                            "offload_to_cpu": device == "cuda",
                        },
                    )
                    try:
                        llm_res = llm.initialize(**lm_kwargs)
                    except Exception:
                        continue
                    llm_ok = (
                        bool(llm_res[1])
                        if isinstance(llm_res, tuple) and len(llm_res) >= 2
                        else bool(llm_res)
                    )
                    if llm_ok:
                        self._llm_handler = llm
                        break
                if self._llm_handler is not None:
                    break

        is_turbo = "turbo" in active_dit.lower()
        steps = 8 if is_turbo else (50 if eff_qmode == "ultra" else 45)
        cfg_scale = 1.0 if is_turbo else 7.0
        lm_cfg = 2.5 if eff_qmode == "ultra" else (2.2 if eff_qmode == "high" else 2.0)
        eff_lyrics = "[Instrumental]" if instrumental else (lyrics or "[Instrumental]")
        eff_neg = (negative_prompt or "").strip() or DEFAULT_BGM_NEGATIVE_PROMPT
        use_thinking = self._llm_handler is not None and eff_task == "text2music"

        outputs: list[EngineOutput] = []
        with tempfile.TemporaryDirectory(prefix="soundforge_acestep_") as td:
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

            # Chunk into max 2-per-pass on GPU to stay VRAM-safe with 4B XL-SFT
            max_chunk = 2 if ("xl" in active_dit.lower() or eff_batch > 2) else eff_batch
            done = 0
            while done < eff_batch:
                chunk_n = min(max_chunk, eff_batch - done)
                chunk_seeds = [base_seed + done + i for i in range(chunk_n)]
                raw_params: dict[str, Any] = {
                    "task_type": eff_task,
                    "caption": prompt,
                    "lyrics": eff_lyrics,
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
                params = GenerationParams(**_filter_callable_kwargs(GenerationParams, raw_params))
                raw_cfg = {
                    "batch_size": chunk_n,
                    "audio_format": "wav",
                    "use_random_seed": False,
                    "seeds": chunk_seeds,
                }
                gen_cfg = GenerationConfig(**_filter_callable_kwargs(GenerationConfig, raw_cfg))
                chunk_dir = td_path / f"chunk_{done}"
                chunk_dir.mkdir(parents=True, exist_ok=True)
                result = generate_music(
                    dit_handler=self._dit_handler,
                    llm_handler=self._llm_handler if use_thinking else None,
                    params=params,
                    config=gen_cfg,
                    save_dir=str(chunk_dir),
                )
                if not getattr(result, "success", False) or not getattr(result, "audios", None):
                    raise RuntimeError(
                        f"ACE-Step 1.5 generation failed: {getattr(result, 'error', 'unknown')}"
                    )
                for idx_in_chunk, audio_item in enumerate(result.audios[:chunk_n]):
                    audio_path = Path(audio_item["path"])
                    wav_bytes, sr, ch, dur_ms = _sanitize_bgm_wav_24bit(
                        audio_path, ceiling_dbfs=-1.0
                    )
                    outputs.append(
                        EngineOutput(
                            wav_bytes=wav_bytes,
                            sample_rate=sr,
                            channels=ch,
                            duration_ms=dur_ms,
                            seed=chunk_seeds[min(idx_in_chunk, len(chunk_seeds) - 1)],
                            model_id=f"{self.model_id} ({active_dit})",
                            license_id=self.license_id,
                            dit_config=active_dit,
                            quality_mode=eff_qmode,
                        )
                    )
                done += chunk_n

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return outputs

    def generate(
        self,
        *,
        prompt: str,
        duration_sec: float,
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
    ) -> EngineOutput:
        return self.generate_batch(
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
        )[0]
