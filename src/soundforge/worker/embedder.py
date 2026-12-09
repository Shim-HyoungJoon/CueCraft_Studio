"""Lazy-loaded worker CLAP audio-text texture embedder (`POST /embed/audio`)."""

from __future__ import annotations

import gc
import io
import os
from typing import Any

import numpy as np
import soundfile as sf

from soundforge.core.embeddings import CLAP_MODEL_KEY, l2_normalize


class ClapAudioEmbedder:
    """Optional Hugging Face CLAP encoder hosted on the SoundForge worker (8GB VRAM safe)."""

    model_key = CLAP_MODEL_KEY

    def __init__(self, hf_model_id: str | None = None) -> None:
        self.hf_model_id = hf_model_id or os.environ.get(
            "SOUNDFORGE_CLAP_MODEL", "laion/clap-htsat-unfused"
        )
        self._cached_cpu: tuple[Any, Any] | None = None

    @staticmethod
    def is_available() -> bool:
        """Return True only when optional torch + transformers packages are installed."""
        try:
            import torch  # noqa: F401
            from transformers import ClapModel, ClapProcessor  # noqa: F401

            return True
        except ImportError:
            return False

    def embed_audio(self, wav_bytes: bytes, *, prompt: str | None = None) -> dict[str, Any]:
        """Compute L2-normalized 512D audio texture embedding and optional text alignment."""
        try:
            import torch  # type: ignore[import-not-found]
            from scipy import signal
            from transformers import ClapModel, ClapProcessor  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "CLAP 임베딩 패키지(torch, transformers)가 워커에 설치되지 않았습니다. "
                "클라이언트는 자동으로 32D CPU 음향 텍스처 임베딩으로 폴백됩니다."
            ) from exc

        samples, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
        mono = np.mean(samples, axis=1).astype(np.float32)
        target_sr = 48000
        if sr != target_sr and mono.size > 0:
            new_len = max(1, int(round(mono.shape[0] * (target_sr / float(sr)))))
            mono = signal.resample(mono, new_len).astype(np.float32)

        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        keep_cached = device == "cpu"
        model = None
        try:
            if keep_cached and self._cached_cpu is not None:
                model, processor = self._cached_cpu
            else:
                processor = ClapProcessor.from_pretrained(self.hf_model_id)
                model = ClapModel.from_pretrained(self.hf_model_id).to(device).eval()
                if keep_cached:
                    self._cached_cpu = (model, processor)

            with torch.inference_mode():
                a_inputs = processor(audios=mono, sampling_rate=target_sr, return_tensors="pt")
                a_inputs = {k: v.to(device) for k, v in a_inputs.items()}
                a_feat = model.get_audio_features(**a_inputs)
                audio_vec = l2_normalize(a_feat[0].detach().cpu().numpy())

                text_align: float | None = None
                if prompt and prompt.strip():
                    t_inputs = processor(text=[prompt.strip()], return_tensors="pt", padding=True)
                    t_inputs = {k: v.to(device) for k, v in t_inputs.items()}
                    t_feat = model.get_text_features(**t_inputs)
                    text_vec = l2_normalize(t_feat[0].detach().cpu().numpy())
                    text_align = round(float(np.dot(audio_vec, text_vec)), 4)

            return {
                "model_key": self.model_key,
                "dim": int(audio_vec.size),
                "audio_embedding": [round(float(x), 6) for x in audio_vec],
                "text_alignment": text_align,
            }
        finally:
            if not keep_cached and model is not None:
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
