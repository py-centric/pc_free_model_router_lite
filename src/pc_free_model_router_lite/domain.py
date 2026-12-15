from __future__ import annotations

import dataclasses
import enum
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol

from typing_extensions import TypedDict


class DataTier(str, enum.Enum):
    OSS = "oss"
    PROPRIETARY = "proprietary"


class ProviderTier(str, enum.Enum):
    FREE = "free"
    PAID = "paid"


class ModelCapability(str, enum.Enum):
    CHAT = "chat"
    EMBEDDING = "embedding"
    IMAGE = "image"


@dataclasses.dataclass(frozen=True, slots=True)
class Provider:
    name: str
    tier: ProviderTier
    data_tier: DataTier
    capabilities: frozenset[ModelCapability]
    base_url: str
    api_key_env: str | None = None
    max_tokens: int = 4096
    cost_per_1k_tokens_cents: int = 0
    daily_quota_tokens: int = 100000
    cooldown_until: int = 0

    def is_available(self, now: int | None = None) -> bool:
        if now is None:
            now = int(time.time())
        return self.cooldown_until <= now

    def with_cooldown(self, seconds: int) -> Provider:
        return dataclasses.replace(self, cooldown_until=int(time.time()) + seconds)


@dataclasses.dataclass(frozen=True, slots=True)
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ChatRequest:
    model: str
    messages: list[Message]
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False
    data_tier: DataTier = DataTier.OSS
    request_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)

    def estimated_tokens(self) -> int:
        total = 0
        for msg in self.messages:
            total += len(msg.content) // 4
        return max(total, 1)


@dataclasses.dataclass(frozen=True, slots=True)
class ChatChunk:
    request_id: str
    model: str
    choices: list[dict[str, Any]]
    usage: dict[str, int] | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ChatResponse:
    request_id: str
    model: str
    choices: list[dict[str, Any]]
    usage: dict[str, int]
    provider: str
    cost_cents: int


@dataclasses.dataclass(frozen=True, slots=True)
class EmbeddingRequest:
    model: str
    inputs: list[str]
    encoding_format: str = "float"
    request_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)

    def estimated_tokens(self) -> int:
        return sum(max(len(text) // 4, 1) for text in self.inputs)


@dataclasses.dataclass(frozen=True, slots=True)
class EmbeddingResponse:
    request_id: str
    model: str
    embeddings: list[list[float]]
    usage: dict[str, int]


@dataclasses.dataclass(frozen=True, slots=True)
class QuotaSnapshot:
    provider: str
    remaining_tokens: int
    used_tokens: int
    daily_limit: int
    cost_cents: int
    tier: ProviderTier
    data_tier: DataTier
    cooldown_until: int


@dataclasses.dataclass(frozen=True, slots=True)
class ScrapeJob:
    url: str
    selector: str
    data_tier: DataTier = DataTier.OSS
    job_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)


@dataclasses.dataclass(frozen=True, slots=True)
class ScrapeResult:
    job_id: str
    url: str
    data: list[dict[str, Any]]
    data_tier: DataTier
    timestamp: int = dataclasses.field(default_factory=lambda: int(time.time()))


class JSONOutput(TypedDict):
    ok: bool
    data: dict[str, Any] | list[Any] | None
    error: str | None


def make_json_output(ok: bool, data: Any = None, error: str | None = None) -> JSONOutput:
    return {"ok": ok, "data": data, "error": error}


class ProviderPort(Protocol):
    def chat_completions(self, request: ChatRequest) -> AsyncIterator[ChatChunk]: ...

    async def health_check(self) -> bool: ...


class QuotaStorePort(Protocol):
    async def get_remaining(self, provider: str) -> int: ...

    async def decrement(self, provider: str, tokens: int) -> bool: ...

    async def get_snapshot(self, provider: str) -> QuotaSnapshot: ...

    async def reset_daily(self, provider: str) -> None: ...

    async def set_cooldown(self, provider: str, seconds: int) -> None: ...


class BrowserPort(Protocol):
    async def goto(self, url: str) -> Any: ...

    async def extract(self, selector: str) -> list[dict[str, Any]]: ...

    async def close(self) -> None: ...


class WPApiPort(Protocol):
    async def posts(self, args: dict[str, Any]) -> list[dict[str, Any]]: ...

    async def media_upload(self, file_path: str, alt_text: str) -> dict[str, Any]: ...


class CLICommandPort(Protocol):
    def execute(self, argv: list[str]) -> JSONOutput: ...


class ConfigPort(Protocol):
    def get_providers(self) -> list[Provider]: ...

    def get_encryption_key(self) -> bytes: ...

    def get_db_path(self) -> str: ...

    def get_wp_config(self) -> dict[str, Any] | None: ...