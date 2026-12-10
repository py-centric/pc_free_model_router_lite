from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING

import aiosqlite

from .domain import QuotaSnapshot
from .ports import PIIGuardPort, QuotaStorePort, QuotaTrackerPort

if TYPE_CHECKING:
    from .quota_store import SQLiteQuotaStore


@dataclass(frozen=True, slots=True)
class QuotaTracker(QuotaTrackerPort):
    guard: PIIGuardPort
    store: QuotaStorePort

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