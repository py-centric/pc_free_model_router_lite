from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from .domain import ChatChunk, ChatRequest, ChatResponse, Provider, ProviderPort
from .http_provider import HTTPProviderAdapter
from .ports import FailoverEnginePort

if TYPE_CHECKING:
    from .http_provider import HTTPProviderAdapter


@dataclass(frozen=True, slots=True)
class FailoverEngine(FailoverEnginePort):
    adapter_factory: type[HTTPProviderAdapter] = HTTPProviderAdapter

    async def try_provider(
        self, provider: Provider, request: ChatRequest
    ) -> ChatResponse | None:
        adapter = self.adapter_factory(provider=provider)
        chunks = []
        usage = None
        model = request.model
        try:
            async for chunk in adapter.chat_completions(request):
                chunks.extend(chunk.choices)
                if chunk.usage:
                    usage = chunk.usage
                    model = chunk.model
        except Exception:
            return None

        if not chunks:
            return None

        prompt_tokens = usage.get("prompt_tokens", 0) if usage else 0
        completion_tokens = usage.get("completion_tokens", 0) if usage else 0
        total_tokens = prompt_tokens + completion_tokens
        cost_cents = (total_tokens * provider.cost_per_1k_tokens_cents) // 1000

        return ChatResponse(
            request_id=request.request_id,
            model=model,
            choices=chunks,
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": total_tokens},
            provider=provider.name,
            cost_cents=cost_cents,
        )

    def try_provider_stream(
        self, provider: Provider, request: ChatRequest
    ) -> AsyncIterator[ChatChunk] | None:
        adapter = self.adapter_factory(provider=provider)

        async def _stream() -> AsyncIterator[ChatChunk]:
            try:
                async for chunk in adapter.chat_completions(request):
                    yield chunk
            except Exception:
                return

        try:
            return _stream()
        except Exception:
            return None