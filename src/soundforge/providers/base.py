"""Provider interface contracts and strict commercial-safety policy enforcement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

Modality = Literal["sfx", "bgm", "ambience"]

# Models/providers blocked by default when commercial_only=True.
BLOCKED_NON_COMMERCIAL_MODELS: frozenset[str] = frozenset(
    {
        "tangoflux",
        "declare-lab/tangoflux",
        "mmaudio",
        "hkchengrex/mmaudio",
        "musicgen",
        "audiogen",
        "facebook/musicgen-small",
        "facebook/musicgen-medium",
        "facebook/musicgen-large",
        "facebook/audiogen-medium",
        "yue",
        "yue2",
        "multimodal-art-projection/yue",
        "suno_unofficial",
        "udio_unofficial",
        "elevenlabs_free",
    }
)


class CommercialPolicyError(PermissionError):
    """Raised when a provider or model violates commercial release licensing policy."""


class ProviderTimeoutUnknownError(RuntimeError):
    """Raised when an external request timed out after dispatch; billing/result is unknown."""


@dataclass(frozen=True)
class GeneratedAudioArtifact:
    """Raw audio bytes and metadata returned directly by a generation provider."""

    audio_bytes: bytes
    codec_ext: str
    mime_type: str
    seed: int | None = None
    actual_cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderCapabilities:
    """Declarative capability and licensing contract reported by each audio provider."""

    provider_id: str
    model_id: str
    modalities: tuple[Modality, ...]
    max_duration_sec: float
    supports_batch: bool
    supports_reference: bool
    default_output_codec: str
    license_id: str
    commercial_cleared: bool
    terms_url: str
    revenue_cap_usd: int | None = None
    requires_hf_token: bool = False
    is_paid_api: bool = False
    notes: str = ""


@dataclass(frozen=True)
class QuoteResult:
    """Pre-execution cost and parameter estimate returned before any generation call."""

    quote_id: str
    provider_id: str
    model_id: str
    candidate_count: int
    max_calls: int
    estimated_max_usd: float | None
    currency: str = "USD"
    warnings: tuple[str, ...] = field(default_factory=tuple)


class CommercialPolicyGuard:
    """Blocks non-commercial weights, unofficial wrappers, and unverified models."""

    def __init__(self, commercial_only: bool = True) -> None:
        self.commercial_only = commercial_only

    def assert_allowed(self, capabilities: ProviderCapabilities) -> None:
        if not self.commercial_only:
            return

        normalized_ids = {
            capabilities.provider_id.strip().lower(),
            capabilities.model_id.strip().lower(),
        }
        blocked_hit = normalized_ids & BLOCKED_NON_COMMERCIAL_MODELS
        if blocked_hit:
            raise CommercialPolicyError(
                f"Model/provider '{sorted(blocked_hit)[0]}' is blocked under commercial_only "
                "policy (non-commercial weights or unofficial wrapper)."
            )

        if not capabilities.commercial_cleared:
            raise CommercialPolicyError(
                f"Provider '{capabilities.provider_id}' / model '{capabilities.model_id}' "
                f"(license: {capabilities.license_id}) is not cleared for commercial release."
            )


class BaseAudioProvider(ABC):
    """Abstract base class implemented by local workers, remote Modal workers, and paid APIs."""

    @property
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        """Return static capabilities and commercial licensing metadata."""

    @abstractmethod
    def estimate(self, *, duration_sec: float, count: int) -> QuoteResult:
        """Return a cost/call estimate without triggering external generation."""

    @abstractmethod
    def generate_sfx(
        self,
        *,
        prompt: str,
        duration_sec: float,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> GeneratedAudioArtifact:
        """Generate a single SFX candidate and return raw audio bytes."""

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
        task_type: str = "text2music",
        reference_audio_b64: str | None = None,
        src_audio_b64: str | None = None,
        audio_cover_strength: float = 0.72,
        repainting_start: float | None = None,
        repainting_end: float | None = None,
    ) -> GeneratedAudioArtifact:
        """Generate a single BGM/ambience candidate and return raw audio bytes."""
        raise NotImplementedError(
            f"Provider '{self.capabilities.provider_id}' does not support BGM generation."
        )
