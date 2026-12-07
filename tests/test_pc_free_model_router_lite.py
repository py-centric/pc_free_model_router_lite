from __future__ import annotations

import os
import tempfile
import time
from dataclasses import replace
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from pc_free_model_router_lite.adapters import (
    ConfigTOMLAdapter,
    FailoverEngine,
    FernetPIIGuard,
    ProviderRegistry,
    QuotaTracker,
    RouterCore,
    SQLiteQuotaStore,
    TyperCLIAdapter,
)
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])