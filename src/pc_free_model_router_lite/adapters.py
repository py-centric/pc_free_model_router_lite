from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import pathlib
import secrets
import time
import urllib.parse
import urllib.request
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import aiosqlite
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from .domain import (
    BrowserPort,
    ChatChunk,
    ChatRequest,
    ChatResponse,
    DataTier,
    Message,
    ModelCapability,
    Provider,
    ProviderPort,
    ProviderTier,
    QuotaSnapshot,
    QuotaStorePort,
    ScrapeJob,
    ScrapeResult,
    WPApiPort,
)
from .ports import (
    FailoverEnginePort,
    HTTPRequestPort,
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
class SQLiteQuotaStore(QuotaStorePort):
    db_path: str

    async def _ensure_schema(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS quota (
                    provider TEXT PRIMARY KEY,
                    used_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_cents INTEGER NOT NULL DEFAULT 0,
                    daily_limit INTEGER NOT NULL DEFAULT 100000,
                    tier TEXT NOT NULL DEFAULT 'free',
                    data_tier TEXT NOT NULL DEFAULT 'oss',
                    cooldown_until INTEGER NOT NULL DEFAULT 0,
                    last_reset_day INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            await db.commit()

    async def get_remaining(self, provider: str) -> int:
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT used_tokens, daily_limit, cooldown_until, last_reset_day FROM quota WHERE provider = ?",
                (provider,),
            ) as cursor:
                row = await cursor.fetchone()
                if not row:
                    return 100000
                used, limit, cooldown, last_reset = row
                now = int(time.time())
                if cooldown > now:
                    return 0
                if last_reset != self._current_day():
                    return limit
                return max(0, limit - used)

    async def decrement(self, provider: str, tokens: int) -> bool:
        await self._ensure_schema()
        remaining = await self.get_remaining(provider)
        if remaining < tokens:
            return False
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO quota (provider, used_tokens, daily_limit, tier, data_tier, last_reset_day)
                VALUES (?, ?, 100000, 'free', 'oss', ?)
                ON CONFLICT(provider) DO UPDATE SET
                    used_tokens = used_tokens + ?,
                    last_reset_day = CASE
                        WHEN last_reset_day != ? THEN ?
                        ELSE last_reset_day
                    END
                """,
                (provider, tokens, self._current_day(), tokens, self._current_day(), self._current_day()),
            )
            await db.commit()
        return True

    async def get_snapshot(self, provider: str) -> QuotaSnapshot:
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT used_tokens, daily_limit, cost_cents, tier, data_tier, cooldown_until, last_reset_day FROM quota WHERE provider = ?",
                (provider,),
            ) as cursor:
                row = await cursor.fetchone()
                if not row:
                    return QuotaSnapshot(
                        provider=provider,
                        remaining_tokens=100000,
                        used_tokens=0,
                        daily_limit=100000,
                        cost_cents=0,
                        tier=ProviderTier.FREE,
                        data_tier=DataTier.OSS,
                        cooldown_until=0,
                    )
                used, limit, cost, tier, data_tier, cooldown, last_reset = row
                now = int(time.time())
                if last_reset != self._current_day():
                    remaining = limit
                else:
                    remaining = max(0, limit - used)
                return QuotaSnapshot(
                    provider=provider,
                    remaining_tokens=remaining,
                    used_tokens=used if last_reset == self._current_day() else 0,
                    daily_limit=limit,
                    cost_cents=cost,
                    tier=ProviderTier(tier),
                    data_tier=DataTier(data_tier),
                    cooldown_until=cooldown if cooldown > now else 0,
                )

    async def reset_daily(self, provider: str) -> None:
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE quota SET used_tokens = 0, last_reset_day = ? WHERE provider = ?",
                (self._current_day(), provider),
            )
            await db.commit()

    async def set_cooldown(self, provider: str, seconds: int) -> None:
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE quota SET cooldown_until = ? WHERE provider = ?",
                (int(time.time()) + seconds, provider),
            )
            await db.commit()

    def _current_day(self) -> int:
        return int(time.time()) // 86400


@dataclass(frozen=True, slots=True)
class HTTPProviderAdapter(ProviderPort):
    provider: Provider
    timeout: int = 30

    async def chat_completions(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        url = f"{self.provider.base_url.rstrip('/')}/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
        }
        if self.provider.api_key_env:
            api_key = os.environ.get(self.provider.api_key_env)
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": request.model,
            "messages": [
                {"role": m.role, "content": m.content, **({"name": m.name} if m.name else {})}
                for m in request.messages
            ],
            "max_tokens": request.max_tokens or self.provider.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": True,
        }
        payload = {k: v for k, v in payload.items() if v is not None}

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        try:
            loop = asyncio.get_event_loop()
            resp = await loop.run_in_executor(None, lambda: urllib.request.urlopen(req, timeout=self.timeout))
            if resp.status != 200:
                error_body = await loop.run_in_executor(None, resp.read)
                raise RuntimeError(f"HTTP {resp.status}: {error_body.decode('utf-8')}")

            async for line in self._read_lines(resp):
                line = line.strip()
                if not line or line == "data: [DONE]":
                    continue
                line = line.removeprefix("data: ")
                try:
                    chunk_data = json.loads(line)
                    choices = chunk_data.get("choices", [])
                    if choices:
                        yield ChatChunk(
                            request_id=request.request_id,
                            model=chunk_data.get("model", request.model),
                            choices=choices,
                            usage=chunk_data.get("usage"),
                        )
                except json.JSONDecodeError:
                    continue
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8")
            raise RuntimeError(f"HTTP {e.code}: {error_body}") from e
        except Exception as exc:
            raise RuntimeError(f"Request failed: {exc}") from exc

    async def _read_lines(self, resp) -> AsyncIterator[str]:
        loop = asyncio.get_event_loop()
        while True:
            line = await loop.run_in_executor(None, resp.readline)
            if not line:
                break
            yield line.decode("utf-8")

    async def health_check(self) -> bool:
        try:
            url = f"{self.provider.base_url.rstrip('/')}/v1/models"
            headers = {}
            if self.provider.api_key_env:
                api_key = os.environ.get(self.provider.api_key_env)
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
            req = urllib.request.Request(url, headers=headers, method="GET")
            loop = asyncio.get_event_loop()
            resp = await loop.run_in_executor(None, lambda: urllib.request.urlopen(req, timeout=10))
            return resp.status == 200
        except Exception:
            return False


@dataclass(frozen=True, slots=True)
class FernetPIIGuard(PIIGuardPort):
    key: bytes

    def __post_init__(self) -> None:
        if len(self.key) != 32:
            raise ValueError("Fernet key must be 32 bytes")

    @property
    def _fernet(self) -> Fernet:
        return Fernet(base64.urlsafe_b64encode(self.key))

    def classify(self, text: str) -> str:
        proprietary_markers = [
            "internal",
            "confidential",
            "proprietary",
            "secret",
            "private",
            "password",
            "api_key",
            "token",
            "credential",
        ]
        text_lower = text.lower()
        for marker in proprietary_markers:
            if marker in text_lower:
                return DataTier.PROPRIETARY.value
        return DataTier.OSS.value

    def encrypt(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode()).decode()

    def decrypt(self, ciphertext: str) -> str:
        return self._fernet.decrypt(ciphertext.encode()).decode()

    def blind_index(self, plaintext: str) -> str:
        return hashlib.sha256(plaintext.encode()).hexdigest()[:16]

    def validate_data_tier(self, request: ChatRequest) -> bool:
        for msg in request.messages:
            classification = self.classify(msg.content)
            if request.data_tier == DataTier.PROPRIETARY and classification == DataTier.OSS.value:
                return False
            if request.data_tier == DataTier.OSS and classification == DataTier.PROPRIETARY.value:
                return False
        return True


@dataclass(frozen=True, slots=True)
class ConfigTOMLAdapter:
    config_path: str
    _config: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._config is not None:
            return self._config
        import tomllib

        with open(self.config_path, "rb") as f:
            config = tomllib.load(f)
        object.__setattr__(self, "_config", config)
        return config

    def get_providers(self) -> list[Provider]:
        config = self._load()
        providers = []
        for p in config.get("providers", []):
            capabilities = frozenset(ModelCapability(c) for c in p.get("capabilities", ["chat"]))
            providers.append(
                Provider(
                    name=p["name"],
                    tier=ProviderTier(p.get("tier", "free")),
                    data_tier=DataTier(p.get("data_tier", "oss")),
                    capabilities=capabilities,
                    base_url=p["base_url"],
                    api_key_env=p.get("api_key_env"),
                    max_tokens=p.get("max_tokens", 4096),
                    cost_per_1k_tokens_cents=p.get("cost_per_1k_tokens_cents", 0),
                    daily_quota_tokens=p.get("daily_quota_tokens", 100000),
                )
            )
        return providers

    def get_encryption_key(self) -> bytes:
        config = self._load()
        key_b64 = config.get("encryption_key")
        if key_b64:
            return base64.urlsafe_b64decode(key_b64)
        passphrase = config.get("encryption_passphrase", "default-passphrase-change-me")
        salt = config.get("encryption_salt", b"pc-free-router-salt")
        if isinstance(salt, str):
            salt = salt.encode()
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
        )
        return kdf.derive(passphrase.encode())

    def get_db_path(self) -> str:
        config = self._load()
        return config.get("db_path", "data/router.db")

    def get_wp_config(self) -> dict[str, Any] | None:
        config = self._load()
        return config.get("wordpress")


@dataclass(frozen=True, slots=True)
class ProviderRegistry(ProviderRegistryPort):
    _providers: dict[str, Provider]

    def __init__(self, providers: list[Provider] | None = None) -> None:
        object.__setattr__(self, "_providers", {p.name: p for p in (providers or [])})

    def register(self, provider: Provider) -> None:
        self._providers[provider.name] = provider

    def unregister(self, name: str) -> None:
        self._providers.pop(name, None)

    def get(self, name: str) -> Provider | None:
        return self._providers.get(name)

    def list_available(self, data_tier: str) -> list[Provider]:
        tier = DataTier(data_tier)
        now = int(time.time())
        return [
            p
            for p in self._providers.values()
            if p.data_tier == tier and p.is_available(now)
        ]

    def list_all(self) -> list[Provider]:
        return list(self._providers.values())


@dataclass(frozen=True, slots=True)
class QuotaTracker(QuotaTrackerPort):
    store: QuotaStorePort
    guard: PIIGuardPort

    async def check_and_reserve(self, provider: str, tokens: int) -> bool:
        return await self.store.decrement(provider, tokens)

    async def record_usage(self, provider: str, tokens: int, cost_cents: int) -> None:
        await self.store.get_snapshot(provider)
        async with aiosqlite.connect(self.store.db_path) as db:
            await db.execute(
                "UPDATE quota SET cost_cents = cost_cents + ? WHERE provider = ?",
                (cost_cents, provider),
            )
            await db.commit()

    async def get_status(self, provider: str) -> QuotaSnapshot:
        return await self.store.get_snapshot(provider)

    async def midnight_reset(self) -> None:
        async with aiosqlite.connect(self.store.db_path) as db:
            async with db.execute("SELECT provider FROM quota") as cursor:
                async for row in cursor:
                    await self.store.reset_daily(row[0])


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

    async def try_provider_stream(
        self, provider: Provider, request: ChatRequest
    ) -> AsyncIterator[ChatChunk] | None:
        adapter = self.adapter_factory(provider=provider)
        try:
            async for chunk in adapter.chat_completions(request):
                yield chunk
        except Exception:
            return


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

    async def execute_stream_with_failover(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        if not self.guard.validate_data_tier(request):
            raise ValueError("Proprietary data detected in OSS request")

        provider = await self.select_provider(request)
        if not provider:
            raise RuntimeError("No available providers with quota")

        for attempt in range(MAX_RETRIES):
            try:
                async for chunk in self.failover.try_provider_stream(provider, request):
                    yield chunk
                return
            except Exception:
                if attempt == MAX_RETRIES - 1:
                    await self.quota.store.set_cooldown(provider.name, COOLDOWN_ON_ERROR)
                    raise
                await asyncio.sleep(2**attempt)

        await self.quota.store.set_cooldown(provider.name, COOLDOWN_ON_QUOTA_EXHAUST)
        raise RuntimeError("All providers exhausted")


@dataclass(frozen=True, slots=True)
class PlaywrightBrowserAdapter(BrowserPort):
    _browser: Any = None
    _page: Any = None

    async def goto(self, url: str) -> Any:
        try:
            from playwright.async_api import async_playwright

            playwright = await async_playwright().start()
            browser = await playwright.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.goto(url, wait_until="networkidle")
            object.__setattr__(self, "_browser", browser)
            object.__setattr__(self, "_page", page)
            return page
        except ImportError:
            loop = asyncio.get_event_loop()
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            resp = await loop.run_in_executor(None, lambda: urllib.request.urlopen(req, timeout=30))
            html = await loop.run_in_executor(None, resp.read)
            return html.decode("utf-8")

    async def extract(self, selector: str) -> list[dict[str, Any]]:
        if self._page is not None:
            try:
                elements = await self._page.query_selector_all(selector)
                results = []
                for el in elements:
                    text = await el.inner_text()
                    href = await el.get_attribute("href")
                    results.append({"text": text, "href": href})
                return results
            except Exception:
                return []
        return []

    async def close(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            object.__setattr__(self, "_browser", None)
            object.__setattr__(self, "_page", None)


@dataclass(frozen=True, slots=True)
class WPRESTAdapter(WPApiPort):
    base_url: str
    username: str
    app_password: str

    def _auth_header(self) -> str:
        import base64

        creds = f"{self.username}:{self.app_password}"
        return f"Basic {base64.b64encode(creds.encode()).decode()}"

    async def posts(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        url = f"{self.base_url.rstrip('/')}/wp-json/wp/v2/posts"
        params = urllib.parse.urlencode(args)
        full_url = f"{url}?{params}"
        req = urllib.request.Request(full_url, headers={"Authorization": self._auth_header()})
        loop = asyncio.get_event_loop()
        resp = await loop.run_in_executor(None, lambda: urllib.request.urlopen(req, timeout=30))
        data = await loop.run_in_executor(None, resp.read)
        return json.loads(data.decode("utf-8"))

    async def media_upload(self, file_path: str, alt_text: str) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}/wp-json/wp/v2/media"
        loop = asyncio.get_event_loop()
        file_data = await loop.run_in_executor(None, lambda: pathlib.Path(file_path).read_bytes())

        boundary = secrets.token_hex(16)
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{os.path.basename(file_path)}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode() + file_data + f"\r\n--{boundary}\r\n".encode()
        body += (
            f'Content-Disposition: form-data; name="alt_text"\r\n\r\n{alt_text}\r\n--{boundary}--\r\n'
        ).encode()

        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": self._auth_header(),
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        resp = await loop.run_in_executor(None, lambda: urllib.request.urlopen(req, timeout=60))
        data = await loop.run_in_executor(None, resp.read)
        return json.loads(data.decode("utf-8"))


@dataclass(frozen=True, slots=True)
class FastAPIAdapter(HTTPRequestPort):
    router: RouterCorePort

    async def handle_chat_completions(self, request: ChatRequest) -> ChatResponse:
        return await self.router.execute_with_failover(request)

    async def handle_stream_chat(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        async for chunk in self.router.execute_stream_with_failover(request):
            yield chunk


from .domain import CLICommandPort, JSONOutput


@dataclass(frozen=True, slots=True)
class TyperCLIAdapter(CLICommandPort):
    router: RouterCorePort | None
    quota: QuotaTrackerPort | None
    registry: ProviderRegistryPort | None
    wp: WPApiPort | None = None
    browser: BrowserPort | None = None

    def execute(self, argv: list[str]) -> JSONOutput:
        if not argv:
            return {"ok": False, "data": None, "error": "No command provided"}

        cmd = argv[0]
        args = argv[1:]

        try:
            if cmd == "chat":
                return self._cmd_chat(args)
            elif cmd == "quota":
                return self._cmd_quota(args)
            elif cmd == "providers":
                return self._cmd_providers(args)
            elif cmd == "scrape":
                return self._cmd_scrape(args)
            elif cmd == "wp":
                return self._cmd_wp(args)
            elif cmd == "reset":
                return self._cmd_reset(args)
            else:
                return {"ok": False, "data": None, "error": f"Unknown command: {cmd}"}
        except Exception as exc:
            return {"ok": False, "data": None, "error": str(exc)}

    def _cmd_chat(self, args: list[str]) -> JSONOutput:
        import asyncio

        if len(args) < 2:
            return {"ok": False, "data": None, "error": "Usage: chat <model> <message> [--data-tier oss|proprietary]"}

        model = args[0]
        message = args[1]
        data_tier = DataTier.OSS
        if "--data-tier" in args:
            idx = args.index("--data-tier")
            if idx + 1 < len(args):
                data_tier = DataTier(args[idx + 1])

        request = ChatRequest(model=model, messages=[Message(role="user", content=message)], data_tier=data_tier)

        async def run() -> ChatResponse:
            assert self.router is not None
            return await self.router.execute_with_failover(request)

        result = asyncio.run(run())
        return {
            "ok": True,
            "data": {
                "request_id": result.request_id,
                "model": result.model,
                "provider": result.provider,
                "content": result.choices[0].get("message", {}).get("content", "") if result.choices else "",
                "usage": result.usage,
                "cost_cents": result.cost_cents,
            },
            "error": None,
        }

    def _cmd_quota(self, args: list[str]) -> JSONOutput:
        import asyncio

        if not args:
            assert self.registry is not None
            providers = self.registry.list_all()
        else:
            assert self.registry is not None
            providers = [self.registry.get(args[0])] if self.registry.get(args[0]) else []

        async def run() -> list[dict[str, Any]]:
            results = []
            for p in providers:
                assert self.quota is not None
                snap = await self.quota.get_status(p.name)
                results.append(
                    {
                        "provider": snap.provider,
                        "remaining_tokens": snap.remaining_tokens,
                        "used_tokens": snap.used_tokens,
                        "daily_limit": snap.daily_limit,
                        "cost_cents": snap.cost_cents,
                        "tier": snap.tier.value,
                        "data_tier": snap.data_tier.value,
                        "cooldown_until": snap.cooldown_until,
                    }
                )
            return results

        return {"ok": True, "data": asyncio.run(run()), "error": None}

    def _cmd_providers(self, args: list[str]) -> JSONOutput:
        data_tier = DataTier.OSS
        if args and args[0] in ("oss", "proprietary"):
            data_tier = DataTier(args[0])

        assert self.registry is not None
        providers = self.registry.list_available(data_tier.value)
        return {
            "ok": True,
            "data": [
                {
                    "name": p.name,
                    "tier": p.tier.value,
                    "data_tier": p.data_tier.value,
                    "capabilities": [c.value for c in p.capabilities],
                    "base_url": p.base_url,
                    "max_tokens": p.max_tokens,
                    "cost_per_1k_tokens_cents": p.cost_per_1k_tokens_cents,
                    "daily_quota_tokens": p.daily_quota_tokens,
                }
                for p in providers
            ],
            "error": None,
        }

    def _cmd_scrape(self, args: list[str]) -> JSONOutput:
        import asyncio

        if len(args) < 2:
            return {"ok": False, "data": None, "error": "Usage: scrape <url> <selector> [--data-tier oss|proprietary]"}

        url = args[0]
        selector = args[1]
        data_tier = DataTier.OSS
        if "--data-tier" in args:
            idx = args.index("--data-tier")
            if idx + 1 < len(args):
                data_tier = DataTier(args[idx + 1])

        if self.browser is None:
            return {"ok": False, "data": None, "error": "Browser not configured"}

        job = ScrapeJob(url=url, selector=selector, data_tier=data_tier)

        async def run() -> ScrapeResult:
            await self.browser.goto(job.url)
            data = await self.browser.extract(job.selector)
            await self.browser.close()
            return ScrapeResult(job_id=job.job_id, url=job.url, data=data, data_tier=job.data_tier)

        result = asyncio.run(run())
        return {"ok": True, "data": {"job_id": result.job_id, "url": result.url, "data": result.data}, "error": None}

    def _cmd_wp(self, args: list[str]) -> JSONOutput:
        import asyncio

        if not args:
            return {"ok": False, "data": None, "error": "Usage: wp <posts|media> [args...]"}

        subcmd = args[0]
        subargs = args[1:]

        if self.wp is None:
            return {"ok": False, "data": None, "error": "WordPress not configured"}

        async def run() -> Any:
            if subcmd == "posts":
                return await self.wp.posts({"per_page": 10, **dict(arg.split("=") for arg in subargs if "=" in arg)})
            elif subcmd == "media":
                if len(subargs) < 2:
                    raise ValueError("Usage: wp media <file_path> <alt_text>")
                return await self.wp.media_upload(subargs[0], subargs[1])
            else:
                raise ValueError(f"Unknown wp subcommand: {subcmd}")

        return {"ok": True, "data": asyncio.run(run()), "error": None}

    def _cmd_reset(self, args: list[str]) -> JSONOutput:
        import asyncio

        if not args:
            return {"ok": False, "data": None, "error": "Usage: reset <provider>"}

        provider = args[0]

        async def run() -> None:
            assert self.quota is not None
            await self.quota.store.reset_daily(provider)

        asyncio.run(run())
        return {"ok": True, "data": {"provider": provider, "reset": True}, "error": None}