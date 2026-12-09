"""Provider registry resolving commercial-safe AI SFX/BGM adapters from project config."""

from __future__ import annotations

import httpx

from soundforge.core.models import ProjectConfig
from soundforge.providers.base import BaseAudioProvider, CommercialPolicyGuard
from soundforge.providers.worker_client import (
    WORKER_BGM_MODEL_CATALOG,
    WORKER_MODEL_CATALOG,
    WorkerBgmProvider,
    WorkerSfxProvider,
)


def resolve_sfx_provider(
    config: ProjectConfig,
    *,
    provider_override: str | None = None,
    http_client: httpx.Client | None = None,
) -> BaseAudioProvider:
    """Instantiate and policy-check the requested SFX generation provider."""
    selected = (provider_override or config.worker.sfx_provider).strip().lower()
    if selected not in WORKER_MODEL_CATALOG:
        avail = ", ".join(sorted(WORKER_MODEL_CATALOG))
        raise KeyError(f"Unknown SFX provider '{selected}'. Available: {avail}")

    # Modal/remote GPU estimated cost per SFX (~$0.004 on L4), local worker = $0.00
    est_cost = 0.004 if config.worker.mode == "remote" else 0.0
    provider = WorkerSfxProvider(
        worker_url=config.worker.worker_url,
        model_key=selected,
        estimated_cost_per_call_usd=est_cost,
        http_client=http_client,
    )
    CommercialPolicyGuard(commercial_only=config.commercial_only).assert_allowed(
        provider.capabilities
    )
    return provider


def resolve_bgm_provider(
    config: ProjectConfig,
    *,
    provider_override: str | None = None,
    http_client: httpx.Client | None = None,
) -> BaseAudioProvider:
    """Instantiate and policy-check the requested commercial-safe BGM generation provider."""
    selected = (provider_override or config.worker.bgm_provider).strip().lower()
    if selected not in WORKER_BGM_MODEL_CATALOG:
        avail = ", ".join(sorted(WORKER_BGM_MODEL_CATALOG))
        raise KeyError(f"Unknown BGM provider '{selected}'. Available: {avail}")

    # Modal L4 estimated cost per ~30s ACE-Step 1.5 generation (~$0.008), local = $0.00
    est_cost = 0.008 if config.worker.mode == "remote" else 0.0
    provider = WorkerBgmProvider(
        worker_url=config.worker.worker_url,
        model_key=selected,
        estimated_cost_per_call_usd=est_cost,
        http_client=http_client,
    )
    CommercialPolicyGuard(commercial_only=config.commercial_only).assert_allowed(
        provider.capabilities
    )
    return provider
