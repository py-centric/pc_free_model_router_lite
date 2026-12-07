from __future__ import annotations

import abc
import json
from typing import Any, AsyncIterator, Protocol

from .domain import (
    ChatChunk,
    ChatRequest,
    ChatResponse,
    CLICommandPort,
    ConfigPort,
    JSONOutput,
    Provider,
    ProviderPort,
    QuotaSnapshot,
    QuotaStorePort,
    ScrapeJob,
    ScrapeResult,
    WPApiPort,
)


class HTTPRequestPort(Protocol):
    async def handle_chat_completions(self, request: ChatRequest) -> ChatResponse: ...

    async def handle_stream_chat(self, request: ChatRequest) -> AsyncIterator[ChatChunk]: ...


class ScrapeCommandPort(Protocol):
    async def scrape(self, job: ScrapeJob) -> ScrapeResult: ...


class RouterCorePort(Protocol):
    def select_provider(self, request: ChatRequest) -> Provider | None: ...

    async def execute_with_failover(self, request: ChatRequest) -> ChatResponse: ...

    async def execute_stream_with_failover(self, request: ChatRequest) -> AsyncIterator[ChatChunk]: ...


class FailoverEnginePort(Protocol):
    async def try_provider(
        self, provider: Provider, request: ChatRequest
    ) -> ChatResponse | None: ...

    async def try_provider_stream(
        self, provider: Provider, request: ChatRequest
    ) -> AsyncIterator[ChatChunk] | None: ...


class QuotaTrackerPort(Protocol):
    async def check_and_reserve(self, provider: str, tokens: int) -> bool: ...

    async def record_usage(self, provider: str, tokens: int, cost_cents: int) -> None: ...

    async def get_status(self, provider: str) -> QuotaSnapshot: ...

    async def midnight_reset(self) -> None: ...


class PIIGuardPort(Protocol):
    def classify(self, text: str) -> str: ...

    def encrypt(self, plaintext: str) -> str: ...

    def decrypt(self, ciphertext: str) -> str: ...

    def blind_index(self, plaintext: str) -> str: ...

    def validate_data_tier(self, request: ChatRequest) -> bool: ...


class ProviderRegistryPort(Protocol):
    def register(self, provider: Provider) -> None: ...

    def unregister(self, name: str) -> None: ...

    def get(self, name: str) -> Provider | None: ...

    def list_available(self, data_tier: str) -> list[Provider]: ...

    def list_all(self) -> list[Provider]: ...