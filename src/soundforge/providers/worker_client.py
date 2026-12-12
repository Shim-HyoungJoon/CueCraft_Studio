"""HTTP Worker client provider (Local 127.0.0.1 -> LAN GPU PC -> Modal Serverless).

Standardized on 2 commercial-safe open-source AI models:
  - SFX / Ambience : stabilityai/stable-audio-open-small
  - BGM            : ace-step/ACE-Step-1.5
"""

from __future__ import annotations

import uuid

import httpx

from soundforge.providers.base import (
    BaseAudioProvider,
    GeneratedAudioArtifact,
    ProviderCapabilities,
    ProviderTimeoutUnknownError,
    QuoteResult,
)

WORKER_MODEL_CATALOG: dict[str, ProviderCapabilities] = {
    "stable_audio_open_small": ProviderCapabilities(
        provider_id="local_worker",
        model_id="stabilityai/stable-audio-open-small",
        modalities=("sfx", "ambience"),
        max_duration_sec=11.0,
        supports_batch=True,
        supports_reference=False,
        default_output_codec="wav",
        license_id="stability-community-1m",
        commercial_cleared=True,
        terms_url="https://stability.ai/license",
        revenue_cap_usd=1_000_000,
        requires_hf_token=True,
        is_paid_api=False,
        notes=(
            "Commercial use allowed under Stability AI Community License "
            "for organizations under $1M annual revenue. Requires HF_TOKEN."
        ),
    ),
}

WORKER_BGM_MODEL_CATALOG: dict[str, ProviderCapabilities] = {
    "ace_step_1_5": ProviderCapabilities(
        provider_id="local_worker",
        model_id="ace-step/ACE-Step-1.5",
        modalities=("bgm", "ambience"),
        max_duration_sec=300.0,
        supports_batch=True,
        supports_reference=True,
        default_output_codec="wav",
        license_id="MIT",
        commercial_cleared=True,
        terms_url="https://github.com/ace-step/ACE-Step-1.5/blob/main/LICENSE",
        revenue_cap_usd=None,
        requires_hf_token=False,
        is_paid_api=False,
        notes=(
            "MIT commercial-safe music foundation model (trained on licensed, royalty-free, "
            "and MIDI-synthesized data). Recommended on NVIDIA GPU (8GB+ local or Modal L4)."
        ),
    ),
}


class WorkerSfxProvider(BaseAudioProvider):
    """Calls a SoundForge HTTP generation worker `/generate/sfx` (Local, LAN, or Modal)."""

    def __init__(
        self,
        *,
        worker_url: str,
        model_key: str = "stable_audio_open_small",
        estimated_cost_per_call_usd: float = 0.0,
        timeout_sec: float = 600.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if model_key not in WORKER_MODEL_CATALOG:
            avail = ", ".join(sorted(WORKER_MODEL_CATALOG))
            raise KeyError(f"Unknown worker SFX model '{model_key}'. Available: {avail}")
        self.worker_url = worker_url.rstrip("/")
        self.model_key = model_key
        self._caps = WORKER_MODEL_CATALOG[model_key]
        self.estimated_cost_per_call_usd = estimated_cost_per_call_usd
        self.timeout_sec = timeout_sec
        self._http_client = http_client

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def estimate(self, *, duration_sec: float, count: int) -> QuoteResult:
        if duration_sec <= 0 or duration_sec > self._caps.max_duration_sec:
            raise ValueError(
                f"Requested duration {duration_sec}s exceeds '{self.model_key}' limit "
                f"(0 < duration <= {self._caps.max_duration_sec}s)."
            )
        if count < 1 or count > 10:
            raise ValueError("Candidate count must be between 1 and 10.")

        warnings: list[str] = []
        if self._caps.requires_hf_token:
            warnings.append(
                "Requires Hugging Face license agreement + HF_TOKEN on the worker host."
            )

        return QuoteResult(
            quote_id=f"qt_{uuid.uuid4().hex[:12]}",
            provider_id=self._caps.provider_id,
            model_id=self._caps.model_id,
            candidate_count=count,
            max_calls=count,
            estimated_max_usd=round(self.estimated_cost_per_call_usd * count, 6),
            warnings=tuple(warnings),
        )

    def generate_sfx(
        self,
        *,
        prompt: str,
        duration_sec: float,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> GeneratedAudioArtifact:
        if duration_sec <= 0 or duration_sec > self._caps.max_duration_sec:
            raise ValueError(
                f"Duration {duration_sec}s out of range for {self.model_key} "
                f"(max {self._caps.max_duration_sec}s)."
            )

        payload = {
            "model_key": self.model_key,
            "prompt": prompt,
            "duration_sec": duration_sec,
            "seed": seed,
            "negative_prompt": negative_prompt,
        }
        url = f"{self.worker_url}/generate/sfx"

        def _post(client: httpx.Client) -> httpx.Response:
            return client.post(url, json=payload, timeout=self.timeout_sec)

        try:
            if self._http_client is not None:
                resp = _post(self._http_client)
            else:
                with httpx.Client() as client:
                    resp = _post(client)
        except (httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
            raise ProviderTimeoutUnknownError(
                f"Worker request timed out after dispatch to {url}: {exc}"
            ) from exc
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot reach SoundForge worker at {self.worker_url}. "
                "Start it with 'soundforge worker' or point worker_url to your Modal deployment."
            ) from exc

        if resp.status_code >= 500:
            raise RuntimeError(f"Worker error ({resp.status_code}): {resp.text[:300]}")
        if resp.status_code >= 400:
            raise ValueError(f"Worker rejected request ({resp.status_code}): {resp.text[:300]}")

        cost_hdr = resp.headers.get("X-SoundForge-Cost-Usd")
        seed_hdr = resp.headers.get("X-SoundForge-Seed")
        return GeneratedAudioArtifact(
            audio_bytes=resp.content,
            codec_ext=".wav",
            mime_type=resp.headers.get("content-type", "audio/wav"),
            seed=int(seed_hdr) if seed_hdr and seed_hdr.isdigit() else seed,
            actual_cost_usd=(
                float(cost_hdr) if cost_hdr is not None else self.estimated_cost_per_call_usd
            ),
            metadata={
                "worker_url": self.worker_url,
                "model_key": self.model_key,
            },
        )


class WorkerBgmProvider(BaseAudioProvider):
    """Calls a SoundForge HTTP worker `/generate/bgm` endpoint (Local / LAN / Modal)."""

    def __init__(
        self,
        *,
        worker_url: str,
        model_key: str = "ace_step_1_5",
        estimated_cost_per_call_usd: float = 0.0,
        timeout_sec: float = 900.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if model_key not in WORKER_BGM_MODEL_CATALOG:
            avail = ", ".join(sorted(WORKER_BGM_MODEL_CATALOG))
            raise KeyError(f"Unknown worker BGM model '{model_key}'. Available: {avail}")
        self.worker_url = worker_url.rstrip("/")
        self.model_key = model_key
        self._caps = WORKER_BGM_MODEL_CATALOG[model_key]
        self.estimated_cost_per_call_usd = estimated_cost_per_call_usd
        self.timeout_sec = timeout_sec
        self._http_client = http_client

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def estimate(self, *, duration_sec: float, count: int) -> QuoteResult:
        if duration_sec < 2.0 or duration_sec > self._caps.max_duration_sec:
            raise ValueError(
                f"Requested BGM duration {duration_sec}s exceeds '{self.model_key}' range "
                f"(2.0s <= duration <= {self._caps.max_duration_sec}s)."
            )
        if count < 1 or count > 6:
            raise ValueError("BGM candidate count must be between 1 and 6.")

        warnings: list[str] = [
            "ACE-Step 1.5 XL-SFT (MIT · 50스텝 · CFG 7.0 + 스튜디오 마스터링)로 "
            "NVIDIA GPU(Modal L4 / 로컬 16GB+)에서 최고품질로 생성합니다."
        ]
        return QuoteResult(
            quote_id=f"qt_{uuid.uuid4().hex[:12]}",
            provider_id=self._caps.provider_id,
            model_id=self._caps.model_id,
            candidate_count=count,
            max_calls=count,
            estimated_max_usd=round(self.estimated_cost_per_call_usd * count, 6),
            warnings=tuple(warnings),
        )

    def generate_sfx(
        self,
        *,
        prompt: str,
        duration_sec: float,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> GeneratedAudioArtifact:
        raise NotImplementedError("Use WorkerSfxProvider for SFX generation.")

    def generate_bgm(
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
    ) -> GeneratedAudioArtifact:
        payload = {
            "model_key": self.model_key,
            "prompt": prompt,
            "duration_sec": duration_sec,
            "bpm": bpm,
            "instrumental": instrumental,
            "seed": seed,
            "lyrics": lyrics,
            "negative_prompt": negative_prompt,
            "quality_mode": quality_mode,
        }
        url = f"{self.worker_url}/generate/bgm"

        def _post(client: httpx.Client) -> httpx.Response:
            return client.post(url, json=payload, timeout=self.timeout_sec)

        try:
            if self._http_client is not None:
                resp = _post(self._http_client)
            else:
                with httpx.Client() as client:
                    resp = _post(client)
        except (httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
            raise ProviderTimeoutUnknownError(
                f"Worker BGM request timed out after dispatch to {url}: {exc}"
            ) from exc
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot reach SoundForge worker at {self.worker_url}. "
                "Start it with 'soundforge worker' or point worker_url to your Modal deployment."
            ) from exc

        if resp.status_code >= 500:
            raise RuntimeError(f"Worker error ({resp.status_code}): {resp.text[:400]}")
        if resp.status_code >= 400:
            raise ValueError(f"Worker rejected BGM request ({resp.status_code}): {resp.text[:400]}")

        cost_hdr = resp.headers.get("X-SoundForge-Cost-Usd")
        seed_hdr = resp.headers.get("X-SoundForge-Seed")
        return GeneratedAudioArtifact(
            audio_bytes=resp.content,
            codec_ext=".wav",
            mime_type=resp.headers.get("content-type", "audio/wav"),
            seed=int(seed_hdr) if seed_hdr and seed_hdr.isdigit() else seed,
            actual_cost_usd=(
                float(cost_hdr) if cost_hdr is not None else self.estimated_cost_per_call_usd
            ),
            metadata={
                "worker_url": self.worker_url,
                "model_key": self.model_key,
                "quality_mode": resp.headers.get("X-SoundForge-Quality-Mode", quality_mode),
                "dit_config": resp.headers.get("X-SoundForge-Dit-Config", ""),
            },
        )
