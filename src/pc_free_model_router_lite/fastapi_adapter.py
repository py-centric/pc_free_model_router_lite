from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

from .domain import ChatChunk, ChatRequest, ChatResponse
from .ports import HTTPRequestPort, RouterCorePort


@dataclass(frozen=True, slots=True)
class FastAPIAdapter(HTTPRequestPort):
    router: RouterCorePort

    async def handle_chat_completions(self, request: ChatRequest) -> ChatResponse:
        return await self.router.execute_with_failover(request)

    def handle_stream_chat(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        async def _stream() -> AsyncIterator[ChatChunk]:
            async for chunk in self.router.execute_stream_with_failover(request):
                yield chunk
        return _stream()