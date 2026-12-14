from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass

from .domain import ChatChunk, ChatRequest, ChatResponse, Provider
from .ports import (
    FailoverEnginePort,
    PIIGuardPort,
    ProviderRegistryPort,
    QuotaTrackerPort,
    RouterCorePort,
)

MIDNIGHT_RESET_HOUR = 0
MIDNIGHT_RESET_MINUTE = 0
MIDNIGHT_RESET_SECOND = 0
COOLDOWN_ON_QUOTA_EXHAUST = 3600
COOLDOWN_ON_ERROR = 60
MAX_RETRIES = 3


@dataclass(frozen=True, slots=True)
class RouterCore(RouterCorePort):
    registry: ProviderRegistryPort
    quota: QuotaTrackerPort
    failover: FailoverEnginePort
    guard: PIIGuardPort

    async def select_provider(self, request: ChatRequest) -> Provider | None:
        available = self.registry.list_available(request.data_tier.value)
        if not available:
            return None
        for provider in available:
            if await self.quota.check_and_reserve(provider.name, request.estimated_tokens()):
                return provider
        return None

    async def execute_with_failover(self, request: ChatRequest) -> ChatResponse:
        if not self.guard.validate_data_tier(request):
            raise ValueError("Proprietary data detected in OSS request")

        provider = await self.select_provider(request)
        if not provider:
            raise RuntimeError("No available providers with quota")

        for attempt in range(MAX_RETRIES):
            try:
                result = await self.failover.try_provider(provider, request)
                if result:
                    await self.quota.record_usage(provider.name, result.usage.get("total_tokens", 0), result.cost_cents)
                    return result
            except Exception:
                if attempt == MAX_RETRIES - 1:
                    await self.quota.store.set_cooldown(provider.name, COOLDOWN_ON_ERROR)
                    raise
                await asyncio.sleep(2**attempt)

        await self.quota.store.set_cooldown(provider.name, COOLDOWN_ON_QUOTA_EXHAUST)
        raise RuntimeError("All providers exhausted")

    def execute_stream_with_failover(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        if not self.guard.validate_data_tier(request):
            raise ValueError("Proprietary data detected in OSS request")

        async def _stream_with_retry() -> AsyncIterator[ChatChunk]:
            provider = await self.select_provider(request)
            if not provider:
                raise RuntimeError("No available providers with quota")

            for attempt in range(MAX_RETRIES):
                try:
                    stream = self.failover.try_provider_stream(provider, request)
                    if stream is not None:
                        async for chunk in stream:
                            yield chunk
                        return
                except Exception:
                    if attempt == MAX_RETRIES - 1:
                        await self.quota.store.set_cooldown(provider.name, COOLDOWN_ON_ERROR)
                        raise
                    await asyncio.sleep(2**attempt)

            await self.quota.store.set_cooldown(provider.name, COOLDOWN_ON_QUOTA_EXHAUST)
            raise RuntimeError("All providers exhausted")

        return _stream_with_retry()