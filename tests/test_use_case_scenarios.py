from __future__ import annotations

import time
from collections.abc import AsyncIterator

import pytest

from pc_free_model_router_lite.domain import (
    ChatChunk,
    ChatRequest,
    DataTier,
    Message,
    ModelCapability,
    Provider,
    ProviderTier,
)
from pc_free_model_router_lite.failover_engine import FailoverEngine
from pc_free_model_router_lite.pii_guard import FernetPIIGuard
from pc_free_model_router_lite.quota_store import SQLiteQuotaStore
from pc_free_model_router_lite.quota_tracker import QuotaTracker
from pc_free_model_router_lite.registry import ProviderRegistry
from pc_free_model_router_lite.router_core import RouterCore


@pytest.fixture
def guard() -> FernetPIIGuard:
    return FernetPIIGuard(b"0" * 32)


def oss_provider(
    name: str,
    *,
    cost_per_1k_tokens_cents: int = 0,
    daily_quota_tokens: int = 100000,
    base_url: str = "http://localhost:8080",
) -> Provider:
    return Provider(
        name=name,
        tier=ProviderTier.FREE,
        data_tier=DataTier.OSS,
        capabilities=frozenset([ModelCapability.CHAT]),
        base_url=base_url,
        cost_per_1k_tokens_cents=cost_per_1k_tokens_cents,
        daily_quota_tokens=daily_quota_tokens,
    )


def _build_router(
    registry: ProviderRegistry,
    store: SQLiteQuotaStore,
    guard: FernetPIIGuard,
    failover: FailoverEngine,
) -> RouterCore:
    return RouterCore(
        registry=registry,
        quota=QuotaTracker(store=store, guard=guard),
        failover=failover,
        guard=guard,
    )


class _RateLimitedAdapter:
    """In-process adapter that always fails with HTTP 429. Never touches the network."""

    async def health_check(self) -> bool:
        return False

    def chat_completions(self, request: ChatRequest):
        async def _rate_limited() -> AsyncIterator[ChatChunk]:
            raise RuntimeError("HTTP 429: Too Many Requests")
            yield  # pragma: no cover - unreachable; makes this an async generator function

        return _rate_limited()


class _StubAdapter:
    """In-process adapter that returns one successful chunk. Never touches the network."""

    def __init__(self, provider: Provider, total_tokens: int = 30) -> None:
        self.provider = provider
        self.total_tokens = total_tokens

    async def health_check(self) -> bool:
        return True

    def chat_completions(self, request: ChatRequest):
        async def _gen() -> AsyncIterator[ChatChunk]:
            yield ChatChunk(
                request_id=request.request_id,
                model=request.model,
                choices=[{"message": {"content": "OK"}}],
                usage={
                    "prompt_tokens": self.total_tokens // 2,
                    "completion_tokens": self.total_tokens // 2,
                    "total_tokens": self.total_tokens,
                },
            )

        return _gen()


def _build_failover(adapter_factory) -> FailoverEngine:
    return FailoverEngine(adapter_factory=adapter_factory)


@pytest.mark.asyncio
async def test_ac1_tier_c_oss_routes_cheapest_free_provider_failover_on_429_cooldown(
    tmp_path,
    guard,
) -> None:
    db_path = str(tmp_path / "ac1.db")
    # Cheapest provider is registered first; select_provider picks the lowest-cost
    # healthy provider in registry order.
    cheap = oss_provider("cheap-oss", cost_per_1k_tokens_cents=0)
    backup = oss_provider("backup-oss", cost_per_1k_tokens_cents=5)
    registry = ProviderRegistry([cheap, backup])
    store = SQLiteQuotaStore(db_path)
    calls: list[str] = []

    def adapter_factory(provider: Provider):
        calls.append(provider.name)
        if provider.name == "cheap-oss":
            return _RateLimitedAdapter()
        return _StubAdapter(provider, total_tokens=30)

    failover = _build_failover(adapter_factory)
    router = _build_router(registry, store, guard, failover)
    request = ChatRequest(
        model="tier-c-model",
        messages=[Message(role="user", content="Hello world")],
        data_tier=DataTier.OSS,
    )

    # Cheapest provider returns 429: FailoverEngine maps this to None, the router
    # retries, then marks the provider on cooldown and fails closed for this attempt.
    with pytest.raises(RuntimeError, match="All providers exhausted"):
        await router.execute_with_failover(request)

    assert calls == ["cheap-oss", "cheap-oss", "cheap-oss"]
    assert await store.get_remaining("cheap-oss") == 0
    snap = await store.get_snapshot("cheap-oss")
    assert snap.cooldown_until > int(time.time())

    # The cheap provider is cooled down, so the next request fails over to the next
    # cheapest healthy free provider (backup-oss) and succeeds.
    result = await router.execute_with_failover(request)
    assert result.provider == "backup-oss"
    assert result.cost_cents == 0
    assert isinstance(result.cost_cents, int)
    assert calls == ["cheap-oss", "cheap-oss", "cheap-oss", "backup-oss"]


@pytest.mark.asyncio
async def test_ac2_proprietary_client_request_never_routed_to_oss_free_provider(
    tmp_path,
    guard,
) -> None:
    db_path = str(tmp_path / "ac2.db")
    oss_provider_ = oss_provider("oss-only-free")
    prop_provider = Provider(
        name="proprietary-paid",
        tier=ProviderTier.PAID,
        data_tier=DataTier.PROPRIETARY,
        capabilities=frozenset([ModelCapability.CHAT]),
        base_url="http://localhost:8012",
        cost_per_1k_tokens_cents=10,
        daily_quota_tokens=100000,
    )
    registry = ProviderRegistry([oss_provider_, prop_provider])

    # Registry-level data-tier isolation.
    assert all(p.data_tier == DataTier.OSS for p in registry.list_available("oss"))
    assert all(p.data_tier == DataTier.PROPRIETARY for p in registry.list_available("proprietary"))

    store = SQLiteQuotaStore(db_path)
    calls: list[str] = []

    def adapter_factory(provider: Provider):
        calls.append(provider.name)
        return _StubAdapter(provider, total_tokens=30)

    failover = _build_failover(adapter_factory)
    router = _build_router(registry, store, guard, failover)

    # Proprietary client request with proprietary-marked content routes only to the
    # proprietary provider, never to the OSS-only/free provider.
    request = ChatRequest(
        model="prop-model",
        messages=[Message(role="user", content="Confidential client data")],
        data_tier=DataTier.PROPRIETARY,
    )
    result = await router.execute_with_failover(request)
    assert result.provider == "proprietary-paid"
    assert calls == ["proprietary-paid"]
    assert "oss-only-free" not in calls

    # A proprietary request with only OSS/free providers available must never route
    # to them: no provider with quota is selected.
    oss_only_registry = ProviderRegistry([oss_provider_])
    oss_only_router = _build_router(oss_only_registry, store, guard, failover)
    with pytest.raises(RuntimeError, match="No available providers with quota"):
        await oss_only_router.execute_with_failover(request)

    # An OSS request containing proprietary markers is blocked before any routing.
    oss_request = ChatRequest(
        model="oss-model",
        messages=[Message(role="user", content="internal password token")],
        data_tier=DataTier.OSS,
    )
    with pytest.raises(ValueError, match="Proprietary data detected in OSS request"):
        await oss_only_router.execute_with_failover(oss_request)


@pytest.mark.asyncio
async def test_ac3_daily_token_quota_and_integer_cent_cost_budget_enforcement(
    tmp_path,
    guard,
) -> None:
    db_path = str(tmp_path / "ac3.db")
    # 2000 ZAR cents per 1k tokens, daily quota of 100 tokens. One request of 30
    # tokens costs (30 * 2000) // 1000 = 60 integer ZAR cents.
    provider = oss_provider("zar-oss", cost_per_1k_tokens_cents=2000, daily_quota_tokens=100)
    registry = ProviderRegistry([provider])
    store = SQLiteQuotaStore(db_path, daily_limit=provider.daily_quota_tokens)
    failover = _build_failover(lambda provider: _StubAdapter(provider, total_tokens=30))
    router = _build_router(registry, store, guard, failover)
    request = ChatRequest(
        model="zar-model",
        messages=[Message(role="user", content="x" * 120)],
        data_tier=DataTier.OSS,
    )

    for _ in range(3):
        result = await router.execute_with_failover(request)
        assert result.provider == "zar-oss"
        assert isinstance(result.cost_cents, int)
        assert result.cost_cents == 60

    snap = await store.get_snapshot("zar-oss")
    assert snap.used_tokens == 90
    assert snap.cost_cents == 180
    assert isinstance(snap.cost_cents, int)
    assert snap.remaining_tokens == 10

    # The fourth request exceeds the daily token budget: fail closed, no tokens
    # reserved and no further cost accrued.
    with pytest.raises(RuntimeError, match="No available providers with quota"):
        await router.execute_with_failover(request)

    snap_after = await store.get_snapshot("zar-oss")
    assert snap_after.used_tokens == 90
    assert snap_after.cost_cents == 180
    assert snap_after.remaining_tokens == 10


@pytest.mark.asyncio
async def test_ac4_sqlite_state_ledger_persistence_across_router_restart(
    tmp_path,
    guard,
) -> None:
    db_path = str(tmp_path / "ac4.db")
    store_v1 = SQLiteQuotaStore(db_path)
    await store_v1.decrement("ledger-provider", 250)
    tracker_v1 = QuotaTracker(store=store_v1, guard=guard)
    await tracker_v1.record_usage("ledger-provider", 250, 300)
    await store_v1.set_cooldown("ledger-provider", 3600)

    snap_v1 = await store_v1.get_snapshot("ledger-provider")
    assert snap_v1.used_tokens == 250
    assert snap_v1.cost_cents == 300

    # Simulate a router restart: a brand-new store handle opens the same SQLite file.
    store_v2 = SQLiteQuotaStore(db_path)
    snap_v2 = await store_v2.get_snapshot("ledger-provider")
    assert snap_v2.used_tokens == 250
    assert snap_v2.cost_cents == 300
    assert snap_v2.remaining_tokens == 99750
    assert snap_v2.cooldown_until > int(time.time())
    assert await store_v2.get_remaining("ledger-provider") == 0

    # The restored router can route against the persisted ledger.
    provider = oss_provider("restarted-oss")
    registry = ProviderRegistry([provider])
    store_v3 = SQLiteQuotaStore(db_path)
    failover = _build_failover(lambda provider: _StubAdapter(provider, total_tokens=10))
    router = _build_router(registry, store_v3, guard, failover)
    request = ChatRequest(
        model="restart-model",
        messages=[Message(role="user", content="Hello after restart")],
        data_tier=DataTier.OSS,
    )
    result = await router.execute_with_failover(request)
    assert result.provider == "restarted-oss"
    assert isinstance(result.cost_cents, int)


@pytest.mark.asyncio
async def test_ac5_all_providers_exhausted_graceful_fail_closed_no_external_network(
    tmp_path,
    guard,
) -> None:
    db_path = str(tmp_path / "ac5.db")
    provider = oss_provider("only-oss", base_url="http://localhost:9099")
    registry = ProviderRegistry([provider])
    store = SQLiteQuotaStore(db_path)
    # Failover engine backed only by in-process stubs: no external network is hit.
    failover = _build_failover(lambda provider: _RateLimitedAdapter())
    router = _build_router(registry, store, guard, failover)
    request = ChatRequest(
        model="exhausted-model",
        messages=[Message(role="user", content="Hello")],
        data_tier=DataTier.OSS,
    )

    # Every provider fails: the router fails closed with a clear error instead of
    # returning degraded output or reaching out to the network.
    with pytest.raises(RuntimeError, match="All providers exhausted"):
        await router.execute_with_failover(request)

    # The provider is marked on cooldown; subsequent requests are rejected locally
    # without any network attempt.
    assert await store.get_remaining("only-oss") == 0
    snap = await store.get_snapshot("only-oss")
    assert snap.cooldown_until > int(time.time())
    with pytest.raises(RuntimeError, match="No available providers with quota"):
        await router.execute_with_failover(request)
