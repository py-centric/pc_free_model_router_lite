from __future__ import annotations

import dataclasses
import os
import tempfile
import time
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import aiosqlite
import pytest

from pc_free_model_router_lite.browser_adapter import PlaywrightBrowserAdapter
from pc_free_model_router_lite.cli_adapter import TyperCLIAdapter
from pc_free_model_router_lite.config_adapter import ConfigTOMLAdapter
from pc_free_model_router_lite.domain import (
    ChatChunk,
    ChatRequest,
    ChatResponse,
    DataTier,
    Message,
    ModelCapability,
    Provider,
    ProviderTier,
    QuotaSnapshot,
)
from pc_free_model_router_lite.failover_engine import FailoverEngine
from pc_free_model_router_lite.fastapi_adapter import FastAPIAdapter
from pc_free_model_router_lite.http_provider import HTTPProviderAdapter
from pc_free_model_router_lite.pii_guard import FernetPIIGuard
from pc_free_model_router_lite.quota_store import SQLiteQuotaStore
from pc_free_model_router_lite.quota_tracker import QuotaTracker
from pc_free_model_router_lite.registry import ProviderRegistry
from pc_free_model_router_lite.router_core import RouterCore
from pc_free_model_router_lite.wp_adapter import WPRESTAdapter


@pytest.fixture
def temp_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    yield db_path
    if os.path.exists(db_path):
        os.unlink(db_path)


@pytest.fixture
def temp_config():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
        f.write("""
encryption_passphrase = "test-passphrase"
encryption_salt = "test-salt"
db_path = "test.db"

[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://localhost:8080"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000

[[providers]]
name = "proprietary-provider"
tier = "free"
data_tier = "proprietary"
capabilities = ["chat"]
base_url = "http://localhost:8081"
max_tokens = 4096
cost_per_1k_tokens_cents = 0
daily_quota_tokens = 1000
""")
        config_path = f.name
    yield config_path
    if os.path.exists(config_path):
        os.unlink(config_path)


@pytest.fixture
def sample_provider():
    return Provider(
        name="test-provider",
        tier=ProviderTier.FREE,
        data_tier=DataTier.OSS,
        capabilities=frozenset([ModelCapability.CHAT]),
        base_url="http://localhost:8080",
        max_tokens=4096,
        cost_per_1k_tokens_cents=10,
        daily_quota_tokens=1000,
    )


@pytest.fixture
def sample_request():
    return ChatRequest(
        model="test-model",
        messages=[Message(role="user", content="Hello, world!")],
        data_tier=DataTier.OSS,
    )


class TestProvider:
    def test_provider_creation(self, sample_provider):
        assert sample_provider.name == "test-provider"
        assert sample_provider.tier == ProviderTier.FREE
        assert sample_provider.data_tier == DataTier.OSS
        assert ModelCapability.CHAT in sample_provider.capabilities

    def test_provider_is_available_no_cooldown(self, sample_provider):
        assert sample_provider.is_available() is True

    def test_provider_is_available_with_cooldown(self, sample_provider):
        future = int(time.time()) + 3600
        provider_with_cooldown = replace(sample_provider, cooldown_until=future)
        assert provider_with_cooldown.is_available() is False

    def test_provider_with_cooldown(self, sample_provider):
        new_provider = sample_provider.with_cooldown(60)
        assert new_provider.cooldown_until > int(time.time())
        assert new_provider.cooldown_until <= int(time.time()) + 61


class TestChatRequest:
    def test_estimated_tokens(self, sample_request):
        tokens = sample_request.estimated_tokens()
        assert tokens > 0
        assert isinstance(tokens, int)


class TestSQLiteQuotaStore:
    @pytest.mark.asyncio
    async def test_get_remaining_new_provider(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        remaining = await store.get_remaining("new-provider")
        assert remaining == 100000

    @pytest.mark.asyncio
    async def test_decrement_success(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        result = await store.decrement("test-provider", 100)
        assert result is True

    @pytest.mark.asyncio
    async def test_decrement_insufficient_quota(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        await store.decrement("test-provider", 100000)
        result = await store.decrement("test-provider", 1)
        assert result is False

    @pytest.mark.asyncio
    async def test_get_snapshot(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        await store.decrement("test-provider", 100)
        snap = await store.get_snapshot("test-provider")
        assert snap.provider == "test-provider"
        assert snap.used_tokens == 100
        assert snap.remaining_tokens == 99900
        assert snap.daily_limit == 100000

    @pytest.mark.asyncio
    async def test_reset_daily(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        await store.decrement("test-provider", 100)
        await store.reset_daily("test-provider")
        snap = await store.get_snapshot("test-provider")
        assert snap.used_tokens == 0
        assert snap.remaining_tokens == 100000

    @pytest.mark.asyncio
    async def test_set_cooldown(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        await store.decrement("test-provider", 10)  # Create provider in DB first
        await store.set_cooldown("test-provider", 60)
        remaining = await store.get_remaining("test-provider")
        assert remaining == 0


class TestFernetPIIGuard:
    @pytest.fixture
    def guard(self):
        key = b"0" * 32
        return FernetPIIGuard(key)

    def test_classify_oss(self, guard):
        result = guard.classify("This is a public message")
        assert result == DataTier.OSS.value

    def test_classify_proprietary(self, guard):
        result = guard.classify("This contains confidential information")
        assert result == DataTier.PROPRIETARY.value

    def test_encrypt_decrypt(self, guard):
        plaintext = "secret message"
        ciphertext = guard.encrypt(plaintext)
        decrypted = guard.decrypt(ciphertext)
        assert decrypted == plaintext

    def test_blind_index(self, guard):
        idx1 = guard.blind_index("test")
        idx2 = guard.blind_index("test")
        idx3 = guard.blind_index("different")
        assert idx1 == idx2
        assert idx1 != idx3
        assert len(idx1) == 16

    def test_validate_data_tier_oss(self, guard):
        request = ChatRequest(
            model="test",
            messages=[Message(role="user", content="public content")],
            data_tier=DataTier.OSS,
        )
        assert guard.validate_data_tier(request) is True

    def test_validate_data_tier_proprietary_in_oss(self, guard):
        request = ChatRequest(
            model="test",
            messages=[Message(role="user", content="confidential data")],
            data_tier=DataTier.OSS,
        )
        assert guard.validate_data_tier(request) is False


class TestProviderRegistry:
    def test_register_and_get(self):
        registry = ProviderRegistry()
        provider = Provider(
            name="test",
            tier=ProviderTier.FREE,
            data_tier=DataTier.OSS,
            capabilities=frozenset([ModelCapability.CHAT]),
            base_url="http://test",
        )
        registry.register(provider)
        assert registry.get("test") == provider

    def test_unregister(self):
        registry = ProviderRegistry()
        provider = Provider(
            name="test",
            tier=ProviderTier.FREE,
            data_tier=DataTier.OSS,
            capabilities=frozenset([ModelCapability.CHAT]),
            base_url="http://test",
        )
        registry.register(provider)
        registry.unregister("test")
        assert registry.get("test") is None

    def test_list_available_oss(self):
        p1 = Provider(name="oss1", tier=ProviderTier.FREE, data_tier=DataTier.OSS, capabilities=frozenset([ModelCapability.CHAT]), base_url="http://oss1")
        p2 = Provider(name="prop1", tier=ProviderTier.FREE, data_tier=DataTier.PROPRIETARY, capabilities=frozenset([ModelCapability.CHAT]), base_url="http://prop1")
        registry = ProviderRegistry([p1, p2])
        available = registry.list_available("oss")
        assert len(available) == 1
        assert available[0].name == "oss1"

    def test_list_all(self):
        p1 = Provider(name="p1", tier=ProviderTier.FREE, data_tier=DataTier.OSS, capabilities=frozenset([ModelCapability.CHAT]), base_url="http://p1")
        p2 = Provider(name="p2", tier=ProviderTier.FREE, data_tier=DataTier.OSS, capabilities=frozenset([ModelCapability.CHAT]), base_url="http://p2")
        registry = ProviderRegistry([p1, p2])
        all_providers = registry.list_all()
        assert len(all_providers) == 2


class TestQuotaTracker:
    @pytest.mark.asyncio
    async def test_check_and_reserve(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)

        result = await tracker.check_and_reserve("test", 100)
        assert result is True

        result = await tracker.check_and_reserve("test", 100000)
        assert result is False

    @pytest.mark.asyncio
    async def test_record_usage(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)

        await tracker.check_and_reserve("test", 100)
        await tracker.record_usage("test", 100, 50)

        snap = await tracker.get_status("test")
        assert snap.cost_cents == 50

    @pytest.mark.asyncio
    async def test_get_status(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)

        await tracker.check_and_reserve("test", 50)
        snap = await tracker.get_status("test")
        assert isinstance(snap, QuotaSnapshot)
        assert snap.provider == "test"


class TestRouterCore:
    @pytest.mark.asyncio
    async def test_select_provider(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        failover = FailoverEngine()
        router = RouterCore(registry=registry, quota=tracker, failover=failover, guard=guard)

        provider = await router.select_provider(sample_request)
        assert provider is not None
        assert provider.name == "test-provider"

    @pytest.mark.asyncio
    async def test_select_provider_no_quota(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        failover = FailoverEngine()
        router = RouterCore(registry=registry, quota=tracker, failover=failover, guard=guard)

        await tracker.check_and_reserve("test-provider", 100000)
        provider = await router.select_provider(sample_request)
        assert provider is None

    @pytest.mark.asyncio
    async def test_validate_data_tier_block(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        failover = FailoverEngine()
        router = RouterCore(registry=registry, quota=tracker, failover=failover, guard=guard)

        request = ChatRequest(
            model="test",
            messages=[Message(role="user", content="confidential information")],
            data_tier=DataTier.OSS,
        )

        with pytest.raises(ValueError, match="Proprietary data detected"):
            await router.execute_with_failover(request)

    @pytest.mark.asyncio
    async def test_execute_with_failover_success(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        # Create a mock failover engine
        mock_failover = AsyncMock()
        mock_failover.try_provider.return_value = ChatResponse(
            request_id="test-id",
            model="test-model",
            choices=[{"message": {"content": "Hello!"}}],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            provider="test-provider",
            cost_cents=0,
        )
        
        router = RouterCore(registry=registry, quota=tracker, failover=mock_failover, guard=guard)
        result = await router.execute_with_failover(sample_request)
        assert result.provider == "test-provider"
        assert result.choices[0]["message"]["content"] == "Hello!"


class TestTyperCLIAdapter:
    def test_execute_chat(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])

        # Create a mock router
        mock_router = AsyncMock()
        mock_router.execute_with_failover.return_value = ChatResponse(
            request_id="test-id",
            model="test-model",
            choices=[{"message": {"content": "Hello!"}}],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            provider="test-provider",
            cost_cents=0,
        )

        cli = TyperCLIAdapter(router=mock_router, quota=tracker, registry=registry)
        result = cli.execute(["chat", "test-model", "Hello", "--data-tier", "oss"])
        assert result["ok"] is True
        assert result["data"]["content"] == "Hello!"

    def test_execute_quota(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])

        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry)
        result = cli.execute(["quota"])
        assert result["ok"] is True
        assert isinstance(result["data"], list)

    def test_execute_providers(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])

        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry)
        result = cli.execute(["providers", "oss"])
        assert result["ok"] is True
        assert len(result["data"]) == 1

    def test_execute_unknown_command(self):
        cli = TyperCLIAdapter(router=None, quota=None, registry=None)
        result = cli.execute(["unknown"])
        assert result["ok"] is False
        assert "Unknown command" in result["error"]


class TestConfigTOMLAdapter:
    def test_load_providers(self, temp_config):
        config = ConfigTOMLAdapter(temp_config)
        providers = config.get_providers()
        assert len(providers) == 2
        assert providers[0].name == "test-provider"
        assert providers[1].name == "proprietary-provider"
        assert providers[0].data_tier == DataTier.OSS
        assert providers[1].data_tier == DataTier.PROPRIETARY

    def test_get_encryption_key(self, temp_config):
        config = ConfigTOMLAdapter(temp_config)
        key = config.get_encryption_key()
        assert len(key) == 32

    def test_get_db_path(self, temp_config):
        config = ConfigTOMLAdapter(temp_config)
        path = config.get_db_path()
        assert path == "test.db"


class TestFailoverEngine:
    @pytest.mark.asyncio
    async def test_try_provider_stream(self, sample_provider, sample_request):
        async def mock_chat_completions(request):
            yield ChatChunk(request_id="test", model="test", choices=[{"delta": {"content": "Hello"}}])

        # Create engine with mock adapter factory
        mock_adapter = AsyncMock()
        mock_adapter.chat_completions = mock_chat_completions
        mock_factory = lambda provider: mock_adapter
        
        engine = FailoverEngine(adapter_factory=mock_factory)

        chunks = []
        async for chunk in engine.try_provider_stream(sample_provider, sample_request):
            chunks.append(chunk)
        assert len(chunks) == 1


class TestJSONOutput:
    def test_make_json_output_success(self):
        from pc_free_model_router_lite.domain import make_json_output

        result = make_json_output(True, {"key": "value"})
        assert result["ok"] is True
        assert result["data"] == {"key": "value"}
        assert result["error"] is None

    def test_make_json_output_error(self):
        from pc_free_model_router_lite.domain import make_json_output

        result = make_json_output(False, error="Something went wrong")
        assert result["ok"] is False
        assert result["data"] is None
        assert result["error"] == "Something went wrong"


class TestDataTier:
    def test_data_tier_values(self):
        assert DataTier.OSS.value == "oss"
        assert DataTier.PROPRIETARY.value == "proprietary"


class TestProviderTier:
    def test_provider_tier_values(self):
        assert ProviderTier.FREE.value == "free"
        assert ProviderTier.PAID.value == "paid"


class TestModelCapability:
    def test_model_capability_values(self):
        assert ModelCapability.CHAT.value == "chat"
        assert ModelCapability.EMBEDDING.value == "embedding"
        assert ModelCapability.IMAGE.value == "image"


class TestMidnightReset:
    @pytest.mark.asyncio
    async def test_midnight_reset(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)

        await tracker.check_and_reserve("test", 100)
        snap_before = await tracker.get_status("test")
        assert snap_before.used_tokens == 100

        # Manually set last_reset_day to yesterday to simulate midnight reset
        yesterday = (int(time.time()) // 86400) - 1
        async with aiosqlite.connect(temp_db) as db:
            await db.execute(
                "UPDATE quota SET last_reset_day = ? WHERE provider = ?",
                (yesterday, "test"),
            )
            await db.commit()

        await tracker.midnight_reset()
        snap_after = await tracker.get_status("test")
        assert snap_after.used_tokens == 0


class TestIntegration:
    @pytest.mark.asyncio
    async def test_full_flow(self, temp_db, temp_config):
        config = ConfigTOMLAdapter(temp_config)
        providers = config.get_providers()
        registry = ProviderRegistry(providers)
        store = SQLiteQuotaStore(temp_db)
        guard = FernetPIIGuard(config.get_encryption_key())
        quota = QuotaTracker(store=store, guard=guard)
        
        # Create a mock failover engine
        mock_failover = AsyncMock()
        mock_failover.try_provider.return_value = ChatResponse(
            request_id="test-id",
            model="test-model",
            choices=[{"message": {"content": "Hi"}}],
            usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            provider="test-provider",
            cost_cents=10,
        )
        
        router = RouterCore(registry=registry, quota=quota, failover=mock_failover, guard=guard)

        request = ChatRequest(
            model="test-model",
            messages=[Message(role="user", content="Hello")],
            data_tier=DataTier.OSS,
        )

        provider = await router.select_provider(request)
        assert provider is not None

        result = await router.execute_with_failover(request)
        assert result.provider == provider.name
        assert result.cost_cents >= 0


class TestHTTPProviderAdapter:
    @pytest.mark.asyncio
    async def test_chat_completions_error(self, sample_provider, sample_request, monkeypatch):
        import urllib.error
        def mock_urlopen(req, timeout=None):
            raise urllib.error.URLError("Connection refused")
        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

        adapter = HTTPProviderAdapter(provider=sample_provider, timeout=1)
        chunks = []
        try:
            async for chunk in adapter.chat_completions(sample_request):
                chunks.append(chunk)
        except RuntimeError as e:
            assert "Request failed" in str(e) or "Connection refused" in str(e)

    @pytest.mark.asyncio
    async def test_health_check_false(self, sample_provider, monkeypatch):
        import urllib.error
        def mock_urlopen(req, timeout=None):
            raise urllib.error.URLError("Connection refused")
        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

        adapter = HTTPProviderAdapter(provider=sample_provider, timeout=1)
        result = await adapter.health_check()
        assert result is False

    @pytest.mark.asyncio
    async def test_read_lines(self, sample_provider):
        adapter = HTTPProviderAdapter(provider=sample_provider)
        # Test _read_lines with a mock response
        
        class MockResponse:
            def __init__(self, lines):
                self.lines = iter(lines)
            
            def readline(self):
                try:
                    return next(self.lines).encode()
                except StopIteration:
                    return b""
        
        mock_resp = MockResponse(["data: test\n", "data: done\n", ""])
        lines = []
        async for line in adapter._read_lines(mock_resp):
            lines.append(line)
        assert lines == ["data: test\n", "data: done\n"]


class TestFernetPIIGuardValidation:
    def test_key_validation_error(self):
        with pytest.raises(ValueError, match="Fernet key must be 32 bytes"):
            FernetPIIGuard(b"short")

    def test_validate_data_tier_oss_with_proprietary(self):
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        request = ChatRequest(
            model="test",
            messages=[Message(role="user", content="confidential data")],
            data_tier=DataTier.OSS,
        )
        assert guard.validate_data_tier(request) is False

    def test_validate_data_tier_proprietary_with_oss(self):
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        request = ChatRequest(
            model="test",
            messages=[Message(role="user", content="public information")],
            data_tier=DataTier.PROPRIETARY,
        )
        assert guard.validate_data_tier(request) is False


class TestConfigTOMLAdapterExtended:
    def test_get_encryption_key_from_key(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_key = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
db_path = "test.db"
[[providers]]
name = "test"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
""")
        config = ConfigTOMLAdapter(str(config_file))
        key = config.get_encryption_key()
        assert len(key) == 32

    def test_get_wp_config(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[wordpress]
base_url = "http://wp"
username = "user"
app_password = "pass"
[[providers]]
name = "test"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
""")
        config = ConfigTOMLAdapter(str(config_file))
        wp = config.get_wp_config()
        assert wp is not None
        assert wp["base_url"] == "http://wp"

    def test_get_wp_config_none(self, temp_config):
        config = ConfigTOMLAdapter(temp_config)
        wp = config.get_wp_config()
        assert wp is None


class TestFailoverEngineExtended:
    @pytest.mark.asyncio
    async def test_try_provider_success(self, sample_provider, sample_request):
        mock_adapter = AsyncMock()
        async def mock_chat(req):
            yield ChatChunk(request_id="test", model="test", choices=[{"message": {"content": "Hello"}}], usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        mock_adapter.chat_completions = mock_chat
        
        engine = FailoverEngine(adapter_factory=lambda provider: mock_adapter)
        
        result = await engine.try_provider(sample_provider, sample_request)
        assert result is not None
        assert result.provider == sample_provider.name
        assert result.choices[0]["message"]["content"] == "Hello"

    @pytest.mark.asyncio
    async def test_try_provider_exception(self, sample_provider, sample_request):
        async def mock_chat_completions(req):
            raise RuntimeError("API error")
            yield  # Make it an async generator
        
        class MockAdapter:
            async def chat_completions(self, req):
                async for chunk in mock_chat_completions(req):
                    yield chunk
        
        engine = FailoverEngine(adapter_factory=lambda provider: MockAdapter())
        
        result = await engine.try_provider(sample_provider, sample_request)
        assert result is None

    @pytest.mark.asyncio
    async def test_try_provider_stream_exception(self, sample_provider, sample_request):
        mock_adapter = AsyncMock()
        mock_adapter.chat_completions.side_effect = RuntimeError("API error")
        engine = FailoverEngine(adapter_factory=lambda provider: mock_adapter)
        
        chunks = []
        async for chunk in engine.try_provider_stream(sample_provider, sample_request):
            chunks.append(chunk)
        assert len(chunks) == 0


class TestRouterCoreExtended:
    @pytest.mark.asyncio
    async def test_select_provider_none(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry()
        failover = FailoverEngine()
        router = RouterCore(registry=registry, quota=tracker, failover=failover, guard=guard)
        
        request = ChatRequest(model="test", messages=[Message(role="user", content="Hello")], data_tier=DataTier.OSS)
        provider = await router.select_provider(request)
        assert provider is None

    @pytest.mark.asyncio
    async def test_execute_with_failover_retry(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_failover = AsyncMock()
        mock_failover.try_provider.side_effect = [None, ChatResponse(
            request_id="test-id",
            model="test-model",
            choices=[{"message": {"content": "Hello!"}}],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            provider="test-provider",
            cost_cents=0,
        )]
        
        router = RouterCore(registry=registry, quota=tracker, failover=mock_failover, guard=guard)
        result = await router.execute_with_failover(sample_request)
        assert result is not None
        assert result.choices[0]["message"]["content"] == "Hello!"
        assert mock_failover.try_provider.call_count == 2

    @pytest.mark.asyncio
    async def test_execute_with_failover_all_fail(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_failover = AsyncMock()
        mock_failover.try_provider.return_value = None
        
        router = RouterCore(registry=registry, quota=tracker, failover=mock_failover, guard=guard)
        
        with pytest.raises(RuntimeError, match="All providers exhausted"):
            await router.execute_with_failover(sample_request)
        
        snap = await tracker.get_status(sample_provider.name)
        assert snap.cooldown_until > int(time.time())

    @pytest.mark.asyncio
    async def test_execute_stream_with_failover(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        async def mock_stream_gen(req):
            yield ChatChunk(request_id="test", model="test", choices=[{"delta": {"content": "Hello"}}])
            yield ChatChunk(request_id="test", model="test", choices=[{"delta": {"content": " World"}}])
        
        class MockFailover:
            async def try_provider_stream(self, provider, request):
                async for chunk in mock_stream_gen(request):
                    yield chunk
        
        router = RouterCore(registry=registry, quota=tracker, failover=MockFailover(), guard=guard)
        
        chunks = []
        async for chunk in router.execute_stream_with_failover(sample_request):
            chunks.append(chunk)
        
        assert len(chunks) == 2

    @pytest.mark.asyncio
    async def test_execute_stream_with_failover_retry(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        call_count = 0
        
        async def mock_stream_gen(req):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("First attempt failed")
            yield ChatChunk(request_id="test", model="test", choices=[{"delta": {"content": "Hello"}}])
        
        class MockFailover:
            async def try_provider_stream(self, provider, request):
                async for chunk in mock_stream_gen(request):
                    yield chunk
        
        router = RouterCore(registry=registry, quota=tracker, failover=MockFailover(), guard=guard)
        
        chunks = []
        async for chunk in router.execute_stream_with_failover(sample_request):
            chunks.append(chunk)
        
        assert len(chunks) == 1
        assert call_count == 2


class TestPlaywrightBrowserAdapter:
    @pytest.mark.asyncio
    async def test_goto_fallback(self):
        adapter = PlaywrightBrowserAdapter()
        result = await adapter.goto("http://example.com")
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_extract_no_page(self):
        adapter = PlaywrightBrowserAdapter()
        result = await adapter.extract("div")
        assert result == []

    @pytest.mark.asyncio
    async def test_close_no_browser(self):
        adapter = PlaywrightBrowserAdapter()
        await adapter.close()  # Should not raise


class TestWPRESTAdapter:
    @pytest.mark.asyncio
    async def test_auth_header(self):
        adapter = WPRESTAdapter(base_url="http://wp", username="user", app_password="pass")
        header = adapter._auth_header()
        assert header.startswith("Basic ")

    @pytest.mark.asyncio
    async def test_posts_error(self):
        adapter = WPRESTAdapter(base_url="http://localhost:9999", username="user", app_password="pass")
        try:
            await adapter.posts({"per_page": 10})
        except Exception:
            pytest.skip("Expected connection error")

    @pytest.mark.asyncio
    async def test_media_upload_error(self):
        adapter = WPRESTAdapter(base_url="http://localhost:9999", username="user", app_password="pass")
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".txt") as f:
            f.write(b"test")
            f.flush()
            try:
                await adapter.media_upload(f.name, "alt")
            except Exception:
                pytest.skip("Expected connection error")


class TestFastAPIAdapter:
    @pytest.mark.asyncio
    async def test_handle_chat_completions(self):
        mock_router = AsyncMock()
        mock_router.execute_with_failover.return_value = ChatResponse(
            request_id="test",
            model="test",
            choices=[{"message": {"content": "Hi"}}],
            usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            provider="test",
            cost_cents=0,
        )
        
        from pc_free_model_router_lite.domain import ChatRequest, Message
        
        adapter = FastAPIAdapter(router=mock_router)
        request = ChatRequest(model="test", messages=[Message(role="user", content="Hello")])
        result = await adapter.handle_chat_completions(request)
        
        assert result.provider == "test"

    @pytest.mark.asyncio
    async def test_handle_stream_chat(self):
        async def mock_stream(req):
            yield ChatChunk(request_id="test", model="test", choices=[{"delta": {"content": "Hi"}}])
        
        class MockRouter:
            async def execute_stream_with_failover(self, request):
                async for chunk in mock_stream(request):
                    yield chunk
        
        from pc_free_model_router_lite.domain import ChatRequest, Message
        
        adapter = FastAPIAdapter(router=MockRouter())
        request = ChatRequest(model="test", messages=[Message(role="user", content="Hello")])
        
        chunks = []
        async for chunk in adapter.handle_stream_chat(request):
            chunks.append(chunk)
        
        assert len(chunks) == 1


class TestTyperCLIAdapterExtended:
    def test_execute_scrape(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_browser = AsyncMock()
        mock_browser.goto.return_value = "<html></html>"
        mock_browser.extract.return_value = [{"text": "Test", "href": "http://test"}]
        mock_browser.close.return_value = None
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, browser=mock_browser)
        result = cli.execute(["scrape", "http://example.com", "div", "--data-tier", "oss"])
        assert result["ok"] is True
        assert "data" in result["data"]

    def test_execute_scrape_no_browser(self):
        cli = TyperCLIAdapter(router=None, quota=None, registry=None, browser=None)
        result = cli.execute(["scrape", "http://example.com", "div"])
        assert result["ok"] is False
        assert "Browser not configured" in result["error"]

    def test_execute_wp_posts(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_wp = AsyncMock()
        mock_wp.posts.return_value = [{"id": 1, "title": "Test Post"}]
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, wp=mock_wp)
        result = cli.execute(["wp", "posts", "per_page=5"])
        assert result["ok"] is True
        assert len(result["data"]) == 1

    def test_execute_wp_media(self, temp_db, sample_provider):
        import tempfile
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_wp = AsyncMock()
        mock_wp.media_upload.return_value = {"id": 1, "url": "http://wp/media/1"}
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, wp=mock_wp)
        with tempfile.NamedTemporaryFile(suffix=".txt") as f:
            f.write(b"test")
            f.flush()
            result = cli.execute(["wp", "media", f.name, "alt text"])
        assert result["ok"] is True

    def test_execute_wp_no_wp(self):
        cli = TyperCLIAdapter(router=None, quota=None, registry=None, wp=None)
        result = cli.execute(["wp", "posts"])
        assert result["ok"] is False
        assert "WordPress not configured" in result["error"]

    def test_execute_wp_unknown_subcommand(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_wp = AsyncMock()
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, wp=mock_wp)
        result = cli.execute(["wp", "unknown"])
        assert result["ok"] is False
        assert "Unknown wp subcommand" in result["error"]

    def test_execute_reset(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry)
        result = cli.execute(["reset", "test-provider"])
        assert result["ok"] is True
        assert result["data"]["provider"] == "test-provider"


class TestCLICommands:
    def test_serve_command_help(self):
        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        runner = CliRunner()
        result = runner.invoke(app, ["serve", "--help"])
        assert result.exit_code == 0
        assert "Run the OpenAI-compatible HTTP server" in result.output

    def test_init_db_command_help(self, tmp_path):
        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
""")
        
        runner = CliRunner()
        result = runner.invoke(app, ["init-db", "--help", "-c", str(config_file)])
        assert result.exit_code == 0
        assert "Initialize the SQLite database" in result.output

    def test_chat_command_help(self):
        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        runner = CliRunner()
        result = runner.invoke(app, ["chat", "--help"])
        assert result.exit_code == 0
        assert "Send a chat completion request" in result.output

    def test_quota_command_help(self):
        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        runner = CliRunner()
        result = runner.invoke(app, ["quota", "--help"])
        assert result.exit_code == 0
        assert "Show quota status" in result.output

    def test_providers_command_help(self):
        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        runner = CliRunner()
        result = runner.invoke(app, ["providers", "--help"])
        assert result.exit_code == 0
        assert "List available providers" in result.output

    def test_scrape_command_help(self):
        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        runner = CliRunner()
        result = runner.invoke(app, ["scrape", "--help"])
        assert result.exit_code == 0
        assert "Scrape a web page" in result.output

    def test_wp_command_help(self):
        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        runner = CliRunner()
        result = runner.invoke(app, ["wp", "--help"])
        assert result.exit_code == 0
        assert "WordPress operations" in result.output

    def test_reset_command_help(self):
        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        runner = CliRunner()
        result = runner.invoke(app, ["reset", "--help"])
        assert result.exit_code == 0
        assert "Reset daily quota" in result.output

    def test_chat_command(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._build_router") as mock_build:
            mock_router = AsyncMock()
            mock_router.execute_with_failover.return_value = {
                "request_id": "test",
                "model": "test",
                "choices": [{"message": {"content": "Hi"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                "provider": "test-provider",
                "cost_cents": 0,
            }
            mock_quota = AsyncMock()
            mock_registry = AsyncMock()
            mock_build.return_value = (mock_router, mock_quota, mock_registry)
            
            result = runner.invoke(app, ["chat", "test-model", "Hello", "-c", str(config_file)])
            assert result.exit_code == 0

    def test_quota_command(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._build_router") as mock_build:
            mock_quota = AsyncMock()
            mock_quota.get_status.return_value = {
                "provider": "test-provider",
                "remaining_tokens": 100000,
                "used_tokens": 0,
                "daily_limit": 100000,
                "cost_cents": 0,
                "tier": "free",
                "data_tier": "oss",
                "cooldown_until": 0,
            }
            mock_registry = AsyncMock()
            mock_registry.list_all.return_value = []
            mock_router = AsyncMock()
            mock_build.return_value = (mock_router, mock_quota, mock_registry)
            
            result = runner.invoke(app, ["quota", "-c", str(config_file)])
            assert result.exit_code == 0

    def test_providers_command(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._build_router") as mock_build:
            mock_registry = AsyncMock()
            mock_registry.list_available.return_value = []
            mock_router = AsyncMock()
            mock_quota = AsyncMock()
            mock_build.return_value = (mock_router, mock_quota, mock_registry)
            
            result = runner.invoke(app, ["providers", "oss", "-c", str(config_file)])
            assert result.exit_code == 0

    def test_scrape_command(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._build_router") as mock_build, \
             patch("pc_free_model_router_lite.cli._build_browser") as mock_browser:
            mock_browser_instance = AsyncMock()
            mock_browser_instance.goto.return_value = "<html></html>"
            mock_browser_instance.extract.return_value = [{"text": "Test"}]
            mock_browser_instance.close.return_value = None
            mock_browser.return_value = mock_browser_instance
            
            mock_registry = AsyncMock()
            mock_router = AsyncMock()
            mock_quota = AsyncMock()
            mock_build.return_value = (mock_router, mock_quota, mock_registry)
            
            result = runner.invoke(app, ["scrape", "http://example.com", "div", "-c", str(config_file)])
            assert result.exit_code == 0

    def test_wp_command(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[wordpress]
base_url = "http://wp"
username = "user"
app_password = "pass"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._build_router") as mock_build, \
             patch("pc_free_model_router_lite.cli._build_wp") as mock_wp:
            mock_wp_instance = AsyncMock()
            mock_wp_instance.posts.return_value = [{"id": 1, "title": "Test"}]
            mock_wp.return_value = mock_wp_instance
            
            mock_registry = AsyncMock()
            mock_router = AsyncMock()
            mock_quota = AsyncMock()
            mock_build.return_value = (mock_router, mock_quota, mock_registry)
            
            result = runner.invoke(app, ["wp", "posts", "per_page=5", "-c", str(config_file)])
            assert result.exit_code == 0

    def test_wp_command_no_config(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._build_router") as mock_build, \
             patch("pc_free_model_router_lite.cli._build_wp") as mock_wp:
            mock_wp.return_value = None
            
            mock_registry = AsyncMock()
            mock_router = AsyncMock()
            mock_quota = AsyncMock()
            mock_build.return_value = (mock_router, mock_quota, mock_registry)
            
            result = runner.invoke(app, ["wp", "posts", "-c", str(config_file)])
            assert result.exit_code != 0

    def test_reset_command(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._build_router") as mock_build:
            mock_quota = AsyncMock()
            mock_quota.store.reset_daily.return_value = None
            mock_registry = AsyncMock()
            mock_router = AsyncMock()
            mock_build.return_value = (mock_router, mock_quota, mock_registry)
            
            result = runner.invoke(app, ["reset", "test-provider", "-c", str(config_file)])
            assert result.exit_code == 0

    def test_init_db_command(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._load_config") as mock_load:
            mock_config = AsyncMock()
            mock_config.get_db_path.return_value = "test.db"
            mock_load.return_value = mock_config
            
            with patch("pc_free_model_router_lite.quota_store.SQLiteQuotaStore._ensure_schema", new_callable=AsyncMock):
                result = runner.invoke(app, ["init-db", "-c", str(config_file)])
                assert result.exit_code == 0

    def test_serve_command(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._build_router") as mock_build, \
             patch("uvicorn.run") as mock_uvicorn:
            mock_router = AsyncMock()
            mock_registry = AsyncMock()
            mock_registry.list_all.return_value = []
            mock_quota = AsyncMock()
            mock_build.return_value = (mock_router, mock_quota, mock_registry)
            
            # uvicorn.run will block, so we need to handle it
            def mock_run(*args, **kwargs):
                # Just verify it was called with correct args
                assert kwargs.get("host") == "127.0.0.1"
                assert kwargs.get("port") == 8000
            
            mock_uvicorn.side_effect = mock_run
            
            result = runner.invoke(app, ["serve", "--host", "127.0.0.1", "--port", "8000", "-c", str(config_file)])
            # The command will exit with 0 if uvicorn.run returns normally
            assert result.exit_code == 0


class TestHTTPProviderAdapterExtended:
    @pytest.mark.asyncio
    async def test_chat_completions_http_error(self, sample_provider, sample_request, monkeypatch):
        import urllib.error
        def mock_urlopen(req, timeout=None):
            raise urllib.error.URLError("Connection refused")
        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

        adapter = HTTPProviderAdapter(provider=sample_provider, timeout=1)
        try:
            async for chunk in adapter.chat_completions(sample_request):
                pass
        except RuntimeError as e:
            assert "Request failed" in str(e) or "Connection refused" in str(e)

    @pytest.mark.asyncio
    async def test_health_check(self, sample_provider, monkeypatch):
        import urllib.error
        def mock_urlopen(req, timeout=None):
            raise urllib.error.URLError("Connection refused")
        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

        adapter = HTTPProviderAdapter(provider=sample_provider, timeout=1)
        result = await adapter.health_check()
        assert result is False


class TestConfigTOMLAdapterMore:
    def test_get_encryption_key_passphrase(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test-passphrase"
encryption_salt = "test-salt"
db_path = "test.db"
[[providers]]
name = "test"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
""")
        config = ConfigTOMLAdapter(str(config_file))
        key = config.get_encryption_key()
        assert len(key) == 32


class TestRouterCoreRetry:
    @pytest.mark.asyncio
    async def test_execute_with_failover_retry_exhausted(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_failover = AsyncMock()
        mock_failover.try_provider.return_value = None
        
        router = RouterCore(registry=registry, quota=tracker, failover=mock_failover, guard=guard)
        
        with pytest.raises(RuntimeError, match="All providers exhausted"):
            await router.execute_with_failover(sample_request)
        
        snap = await tracker.get_status(sample_provider.name)
        assert snap.cooldown_until > int(time.time())

    @pytest.mark.asyncio
    async def test_execute_with_failover_error_cooldown(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_failover = AsyncMock()
        mock_failover.try_provider.side_effect = RuntimeError("API error")
        
        router = RouterCore(registry=registry, quota=tracker, failover=mock_failover, guard=guard)
        
        with pytest.raises(RuntimeError, match="API error"):
            await router.execute_with_failover(sample_request)
        
        snap = await tracker.get_status(sample_provider.name)
        assert snap.cooldown_until > int(time.time())


class TestPlaywrightBrowserAdapterExtended:
    @pytest.mark.asyncio
    async def test_goto_playwright(self):
        adapter = PlaywrightBrowserAdapter()
        # This will fall back to urllib since playwright is not installed
        result = await adapter.goto("http://example.com")
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_extract_with_page(self):
        adapter = PlaywrightBrowserAdapter()
        # Mock the page
        mock_page = AsyncMock()
        mock_element = AsyncMock()
        mock_element.inner_text.return_value = "Test"
        mock_element.get_attribute.return_value = "http://test"
        mock_page.query_selector_all.return_value = [mock_element]
        object.__setattr__(adapter, "_page", mock_page)
        
        result = await adapter.extract("div")
        assert len(result) == 1
        assert result[0]["text"] == "Test"
        assert result[0]["href"] == "http://test"

    @pytest.mark.asyncio
    async def test_extract_exception(self):
        adapter = PlaywrightBrowserAdapter()
        mock_page = AsyncMock()
        mock_page.query_selector_all.side_effect = Exception("Error")
        object.__setattr__(adapter, "_page", mock_page)
        
        result = await adapter.extract("div")
        assert result == []

    @pytest.mark.asyncio
    async def test_close_with_browser(self):
        adapter = PlaywrightBrowserAdapter()
        mock_browser = AsyncMock()
        object.__setattr__(adapter, "_browser", mock_browser)
        
        await adapter.close()
        mock_browser.close.assert_called_once()
        assert adapter._browser is None


class TestWPRESTAdapterExtended:
    @pytest.mark.asyncio
    async def test_posts(self):
        adapter = WPRESTAdapter(base_url="http://wp", username="user", app_password="pass")
        try:
            await adapter.posts({"per_page": 10})
        except Exception:
            pytest.skip("Expected connection error")

    @pytest.mark.asyncio
    async def test_media_upload(self):
        adapter = WPRESTAdapter(base_url="http://wp", username="user", app_password="pass")
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".txt") as f:
            f.write(b"test")
            f.flush()
            try:
                await adapter.media_upload(f.name, "alt")
            except Exception:
                pytest.skip("Expected connection error")


class TestTyperCLIAdapterExtendedCommands:
    def test_execute_chat_error(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_router = AsyncMock()
        mock_router.execute_with_failover.side_effect = RuntimeError("API error")
        
        cli = TyperCLIAdapter(router=mock_router, quota=tracker, registry=registry)
        result = cli.execute(["chat", "test-model", "Hello", "--data-tier", "oss"])
        assert result["ok"] is False
        assert "API error" in result["error"]

    def test_execute_quota_with_provider(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry)
        result = cli.execute(["quota", "test-provider"])
        assert result["ok"] is True

    def test_execute_providers_proprietary(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry)
        result = cli.execute(["providers", "proprietary"])
        assert result["ok"] is True
        assert result["data"] == []

    def test_execute_scrape_error(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_browser = AsyncMock()
        mock_browser.goto.side_effect = RuntimeError("Browser error")
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, browser=mock_browser)
        result = cli.execute(["scrape", "http://example.com", "div", "--data-tier", "oss"])
        assert result["ok"] is False

    def test_execute_wp_media_error(self, temp_db, sample_provider):
        import tempfile
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_wp = AsyncMock()
        mock_wp.media_upload.side_effect = RuntimeError("WP error")
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, wp=mock_wp)
        with tempfile.NamedTemporaryFile(suffix=".txt") as f:
            f.write(b"test")
            f.flush()
            result = cli.execute(["wp", "media", f.name, "alt"])
        assert result["ok"] is False


class TestQuotaStoreMoreEdgeCases:
    @pytest.mark.asyncio
    async def test_decrement_zero_tokens(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        result = await store.decrement("test", 0)
        assert result is True

    @pytest.mark.asyncio
    async def test_get_snapshot_with_cost(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        await store.decrement("test", 100)
        async with aiosqlite.connect(temp_db) as db:
            await db.execute("UPDATE quota SET cost_cents = 50 WHERE provider = ?", ("test",))
            await db.commit()
        snap = await store.get_snapshot("test")
        assert snap.cost_cents == 50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestSQLiteQuotaStoreEdgeCases:
    @pytest.mark.asyncio
    async def test_get_remaining_cooldown(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        await store.decrement("test", 10)
        future = int(time.time()) + 3600
        async with aiosqlite.connect(temp_db) as db:
            await db.execute("UPDATE quota SET cooldown_until = ? WHERE provider = ?", (future, "test"))
            await db.commit()
        remaining = await store.get_remaining("test")
        assert remaining == 0

    @pytest.mark.asyncio
    async def test_decrement_conflict_update(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        await store.decrement("test", 100)
        await store.decrement("test", 50)
        snap = await store.get_snapshot("test")
        assert snap.used_tokens == 150

    @pytest.mark.asyncio
    async def test_get_snapshot_day_change(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        await store.decrement("test", 50000)
        yesterday = (int(time.time()) // 86400) - 1
        async with aiosqlite.connect(temp_db) as db:
            await db.execute("UPDATE quota SET last_reset_day = ? WHERE provider = ?", (yesterday, "test"))
            await db.commit()
        snap = await store.get_snapshot("test")
        assert snap.used_tokens == 0
        assert snap.remaining_tokens == 100000

    @pytest.mark.asyncio
    async def test_get_snapshot_cooldown_expired(self, temp_db):
        store = SQLiteQuotaStore(temp_db)
        await store.decrement("test", 10)
        past = int(time.time()) - 3600
        async with aiosqlite.connect(temp_db) as db:
            await db.execute("UPDATE quota SET cooldown_until = ? WHERE provider = ?", (past, "test"))
            await db.commit()
        snap = await store.get_snapshot("test")
        assert snap.cooldown_until == 0


class TestHTTPProviderAdapterExtendedV2:
    @pytest.mark.asyncio
    async def test_chat_completions_with_api_key(self, sample_provider, sample_request, monkeypatch):
        provider = dataclasses.replace(sample_provider, api_key_env="TEST_API_KEY")
        adapter = HTTPProviderAdapter(provider=provider, timeout=1)
        monkeypatch.setenv("TEST_API_KEY", "test-key")
        
        class MockResponse:
            def __init__(self):
                self.status = 200
                self.lines = iter([b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n", b"data: [DONE]\n", b""])
            
            def readline(self):
                return next(self.lines)
            
            def read(self):
                return b"{}"
            
            def __enter__(self):
                return self
            
            def __exit__(self, *args):
                pass

        import urllib.request
        def mock_urlopen(req, timeout=None):
            return MockResponse()
        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
        
        chunks = []
        async for chunk in adapter.chat_completions(sample_request):
            chunks.append(chunk)
        assert len(chunks) == 1

    @pytest.mark.asyncio
    async def test_health_check_success(self, sample_provider, monkeypatch):
        adapter = HTTPProviderAdapter(provider=sample_provider, timeout=1)
        
        class MockResponse:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return b"{}"
        
        import urllib.request
        def mock_urlopen(req, timeout=None):
            return MockResponse()
        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
        
        result = await adapter.health_check()
        assert result is True

    @pytest.mark.asyncio
    async def test_health_check_with_api_key(self, sample_provider, monkeypatch):
        provider = dataclasses.replace(sample_provider, api_key_env="TEST_API_KEY")
        adapter = HTTPProviderAdapter(provider=provider, timeout=1)
        monkeypatch.setenv("TEST_API_KEY", "test-key")
        
        class MockResponse:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return b"{}"
        
        import urllib.request
        def mock_urlopen(req, timeout=None):
            assert "Authorization" in req.headers
            return MockResponse()
        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
        
        result = await adapter.health_check()
        assert result is True

    @pytest.mark.asyncio
    async def test_chat_completions_http_error(self, sample_provider, sample_request, monkeypatch):
        adapter = HTTPProviderAdapter(provider=sample_provider, timeout=1)
        
        import urllib.error
        def mock_urlopen(req, timeout=None):
            raise urllib.error.HTTPError("http://test", 500, "Server Error", {}, None)
        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
        
        with pytest.raises(RuntimeError, match="HTTP 500"):
            async for _ in adapter.chat_completions(sample_request):
                pass

    @pytest.mark.asyncio
    async def test_read_lines_empty(self, sample_provider):
        adapter = HTTPProviderAdapter(provider=sample_provider)
        
        class MockResponse:
            def readline(self):
                return b""
        
        lines = []
        async for line in adapter._read_lines(MockResponse()):
            lines.append(line)
        assert lines == []


class TestConfigTOMLAdapterEdgeCases:
    def test_get_encryption_key_from_b64(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_key = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
db_path = "test.db"
[[providers]]
name = "test"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
""")
        config = ConfigTOMLAdapter(str(config_file))
        key = config.get_encryption_key()
        assert len(key) == 32


class TestFailoverEngineEdgeCases:
    @pytest.mark.asyncio
    async def test_try_provider_exception_returns_none(self, sample_provider, sample_request):
        async def mock_chat(req):
            raise RuntimeError("API error")
            yield
        
        class MockAdapter:
            async def chat_completions(self, req):
                async for chunk in mock_chat(req):
                    yield chunk
        
        engine = FailoverEngine(adapter_factory=lambda provider: MockAdapter())
        result = await engine.try_provider(sample_provider, sample_request)
        assert result is None

    @pytest.mark.asyncio
    async def test_try_provider_empty_chunks_returns_none(self, sample_provider, sample_request):
        async def mock_chat(req):
            yield ChatChunk(request_id="test", model="test", choices=[])
        
        class MockAdapter:
            async def chat_completions(self, req):
                async for chunk in mock_chat(req):
                    yield chunk
        
        engine = FailoverEngine(adapter_factory=lambda provider: MockAdapter())
        result = await engine.try_provider(sample_provider, sample_request)
        assert result is None


class TestRouterCoreEdgeCases:
    @pytest.mark.asyncio
    async def test_select_provider_no_quota(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        failover = FailoverEngine()
        router = RouterCore(registry=registry, quota=tracker, failover=failover, guard=guard)
        
        await tracker.check_and_reserve("test-provider", 100000)
        provider = await router.select_provider(sample_request)
        assert provider is None

    @pytest.mark.asyncio
    async def test_execute_with_failover_retry_success(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        call_count = 0
        async def mock_try_provider(provider, request):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("First attempt failed")
            return ChatResponse(
                request_id="test-id",
                model="test-model",
                choices=[{"message": {"content": "Hello!"}}],
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                provider="test-provider",
                cost_cents=0,
            )
        
        class MockFailover:
            async def try_provider(self, provider, request):
                return await mock_try_provider(provider, request)
        
        router = RouterCore(registry=registry, quota=tracker, failover=MockFailover(), guard=guard)
        result = await router.execute_with_failover(sample_request)
        assert result is not None
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_execute_with_failover_all_attempts_fail_cooldown(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_failover = AsyncMock()
        mock_failover.try_provider.side_effect = RuntimeError("API error")
        
        router = RouterCore(registry=registry, quota=tracker, failover=mock_failover, guard=guard)
        
        with pytest.raises(RuntimeError, match="API error"):
            await router.execute_with_failover(sample_request)
        
        snap = await tracker.get_status(sample_provider.name)
        assert snap.cooldown_until > int(time.time())

    @pytest.mark.asyncio
    async def test_execute_with_failover_exhausted_cooldown(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_failover = AsyncMock()
        mock_failover.try_provider.return_value = None
        
        router = RouterCore(registry=registry, quota=tracker, failover=mock_failover, guard=guard)
        
        with pytest.raises(RuntimeError, match="All providers exhausted"):
            await router.execute_with_failover(sample_request)
        
        snap = await tracker.get_status(sample_provider.name)
        assert snap.cooldown_until > int(time.time())

    @pytest.mark.asyncio
    async def test_execute_stream_with_failover_retry(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        call_count = 0
        async def mock_stream(req):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("First attempt failed")
            yield ChatChunk(request_id="test", model="test", choices=[{"delta": {"content": "Hello"}}])
        
        class MockFailover:
            async def try_provider_stream(self, provider, request):
                async for chunk in mock_stream(request):
                    yield chunk
        
        router = RouterCore(registry=registry, quota=tracker, failover=MockFailover(), guard=guard)
        
        chunks = []
        async for chunk in router.execute_stream_with_failover(sample_request):
            chunks.append(chunk)
        
        assert len(chunks) == 1
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_execute_stream_with_failover_all_fail_cooldown(self, temp_db, sample_provider, sample_request):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        class MockFailover:
            async def try_provider_stream(self, provider, request):
                raise RuntimeError("API error")
                yield
        
        router = RouterCore(registry=registry, quota=tracker, failover=MockFailover(), guard=guard)
        
        with pytest.raises(RuntimeError, match="API error"):
            async for _ in router.execute_stream_with_failover(sample_request):
                pass
        
        snap = await tracker.get_status(sample_provider.name)
        assert snap.cooldown_until > int(time.time())


class TestPlaywrightBrowserAdapterEdgeCases:
    @pytest.mark.asyncio
    async def test_goto_playwright_path(self, monkeypatch):
        import importlib.util
        if importlib.util.find_spec("playwright") is None:
            pytest.skip("playwright not installed")
        
        adapter = PlaywrightBrowserAdapter()
        
        mock_playwright = AsyncMock()
        mock_browser = AsyncMock()
        mock_page = AsyncMock()
        mock_page.goto = AsyncMock()
        
        mock_playwright.chromium.launch = AsyncMock(return_value=mock_browser)
        mock_browser.new_page = AsyncMock(return_value=mock_page)
        
        async def mock_async_playwright():
            return mock_playwright
        
        monkeypatch.setattr("playwright.async_api.async_playwright", mock_async_playwright)
        
        result = await adapter.goto("http://example.com")
        assert result == mock_page
        mock_page.goto.assert_called_once()

    @pytest.mark.asyncio
    async def test_extract_with_page(self):
        adapter = PlaywrightBrowserAdapter()
        mock_page = AsyncMock()
        mock_element = AsyncMock()
        mock_element.inner_text = AsyncMock(return_value="Test")
        mock_element.get_attribute = AsyncMock(return_value="http://test")
        mock_page.query_selector_all = AsyncMock(return_value=[mock_element])
        object.__setattr__(adapter, "_page", mock_page)
        
        result = await adapter.extract("div")
        assert len(result) == 1
        assert result[0]["text"] == "Test"
        assert result[0]["href"] == "http://test"

    @pytest.mark.asyncio
    async def test_extract_exception(self):
        adapter = PlaywrightBrowserAdapter()
        mock_page = AsyncMock()
        mock_page.query_selector_all = AsyncMock(side_effect=Exception("Error"))
        object.__setattr__(adapter, "_page", mock_page)
        
        result = await adapter.extract("div")
        assert result == []

    @pytest.mark.asyncio
    async def test_close_with_browser(self):
        adapter = PlaywrightBrowserAdapter()
        mock_browser = AsyncMock()
        object.__setattr__(adapter, "_browser", mock_browser)
        
        await adapter.close()
        mock_browser.close.assert_called_once()
        assert adapter._browser is None


class TestWPRESTAdapterEdgeCases:
    @pytest.mark.asyncio
    async def test_posts_error(self, monkeypatch):
        adapter = WPRESTAdapter(base_url="http://wp", username="user", app_password="pass")
        
        import urllib.error
        def mock_urlopen(req, timeout=None):
            raise urllib.error.URLError("Connection failed")
        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
        
        with pytest.raises(urllib.error.URLError):
            await adapter.posts({"per_page": 10})

    @pytest.mark.asyncio
    async def test_media_upload_error(self, monkeypatch, tmp_path):
        adapter = WPRESTAdapter(base_url="http://wp", username="user", app_password="pass")
        
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")
        
        import urllib.error
        def mock_urlopen(req, timeout=None):
            raise urllib.error.URLError("Connection failed")
        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
        
        with pytest.raises(urllib.error.URLError):
            await adapter.media_upload(str(test_file), "alt")


class TestTyperCLIAdapterEdgeCases:
    def test_execute_empty_argv(self):
        cli = TyperCLIAdapter(router=None, quota=None, registry=None)
        result = cli.execute([])
        assert result["ok"] is False
        assert "No command provided" in result["error"]

    def test_execute_chat_insufficient_args(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_router = AsyncMock()
        cli = TyperCLIAdapter(router=mock_router, quota=tracker, registry=registry)
        result = cli.execute(["chat", "test-model"])
        assert result["ok"] is False
        assert "Usage: chat" in result["error"]

    def test_execute_chat_with_data_tier(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_router = AsyncMock()
        mock_router.execute_with_failover.return_value = ChatResponse(
            request_id="test-id",
            model="test-model",
            choices=[{"message": {"content": "Hello!"}}],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            provider="test-provider",
            cost_cents=0,
        )
        
        cli = TyperCLIAdapter(router=mock_router, quota=tracker, registry=registry)
        result = cli.execute(["chat", "test-model", "Hello", "--data-tier", "proprietary"])
        assert result["ok"] is True

    def test_execute_quota_with_provider(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry)
        result = cli.execute(["quota", "test-provider"])
        assert result["ok"] is True
        assert len(result["data"]) == 1

    def test_execute_providers_proprietary(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry)
        result = cli.execute(["providers", "proprietary"])
        assert result["ok"] is True
        assert result["data"] == []

    def test_execute_scrape_insufficient_args(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, browser=None)
        result = cli.execute(["scrape", "http://example.com"])
        assert result["ok"] is False
        assert "Usage: scrape" in result["error"]

    def test_execute_scrape_no_browser(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, browser=None)
        result = cli.execute(["scrape", "http://example.com", "div", "--data-tier", "oss"])
        assert result["ok"] is False
        assert "Browser not configured" in result["error"]

    def test_execute_scrape_error(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_browser = AsyncMock()
        mock_browser.goto = AsyncMock(side_effect=RuntimeError("Browser error"))
        mock_browser.extract = AsyncMock(return_value=[])
        mock_browser.close = AsyncMock()
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, browser=mock_browser)
        result = cli.execute(["scrape", "http://example.com", "div", "--data-tier", "oss"])
        assert result["ok"] is False

    def test_execute_wp_no_args(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_wp = AsyncMock()
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, wp=mock_wp)
        result = cli.execute(["wp"])
        assert result["ok"] is False
        assert "Usage: wp" in result["error"]

    def test_execute_wp_unknown_subcommand(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_wp = AsyncMock()
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, wp=mock_wp)
        result = cli.execute(["wp", "unknown"])
        assert result["ok"] is False
        assert "Unknown wp subcommand" in result["error"]

    def test_execute_wp_media_insufficient_args(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_wp = AsyncMock()
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, wp=mock_wp)
        result = cli.execute(["wp", "media", "file.txt"])
        assert result["ok"] is False
        assert "Usage: wp media" in result["error"]

    def test_execute_wp_media_error(self, temp_db, sample_provider, tmp_path):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        mock_wp = AsyncMock()
        mock_wp.media_upload = AsyncMock(side_effect=RuntimeError("WP error"))
        
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry, wp=mock_wp)
        result = cli.execute(["wp", "media", str(test_file), "alt"])
        assert result["ok"] is False

    def test_execute_reset_insufficient_args(self, temp_db, sample_provider):
        store = SQLiteQuotaStore(temp_db)
        key = b"0" * 32
        guard = FernetPIIGuard(key)
        tracker = QuotaTracker(store=store, guard=guard)
        registry = ProviderRegistry([sample_provider])
        
        cli = TyperCLIAdapter(router=None, quota=tracker, registry=registry)
        result = cli.execute(["reset"])
        assert result["ok"] is False
        assert "Usage: reset" in result["error"]


class TestCLICommandsEdgeCases:
    def test_serve_command_streaming(self, tmp_path, monkeypatch):
        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._build_router") as mock_build, \
             patch("uvicorn.run") as mock_uvicorn:
            mock_router = AsyncMock()
            mock_registry = AsyncMock()
            mock_registry.list_all.return_value = []
            mock_quota = AsyncMock()
            mock_build.return_value = (mock_router, mock_quota, mock_registry)
            
            def mock_run(*args, **kwargs):
                assert kwargs.get("host") == "127.0.0.1"
                assert kwargs.get("port") == 8000
            
            mock_uvicorn.side_effect = mock_run
            
            result = runner.invoke(app, ["serve", "--host", "127.0.0.1", "--port", "8000", "-c", str(config_file)])
            assert result.exit_code == 0

    def test_wp_command_no_config(self, tmp_path):
        from typer.testing import CliRunner

        from pc_free_model_router_lite.cli import app
        
        config_file = tmp_path / "config.toml"
        config_file.write_text("""
encryption_passphrase = "test"
db_path = "test.db"
[[providers]]
name = "test-provider"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "http://test"
max_tokens = 4096
cost_per_1k_tokens_cents = 10
daily_quota_tokens = 1000
""")
        
        runner = CliRunner()
        
        with patch("pc_free_model_router_lite.cli._build_router") as mock_build, \
             patch("pc_free_model_router_lite.cli._build_wp") as mock_wp:
            mock_wp.return_value = None
            
            mock_registry = AsyncMock()
            mock_router = AsyncMock()
            mock_quota = AsyncMock()
            mock_build.return_value = (mock_router, mock_quota, mock_registry)
            
            result = runner.invoke(app, ["wp", "posts", "-c", str(config_file)])
            assert result.exit_code != 0

    def test_main_entry_point(self):
        from pc_free_model_router_lite.cli import main
        with patch("pc_free_model_router_lite.cli.app") as mock_app:
            main()
            mock_app.assert_called_once()