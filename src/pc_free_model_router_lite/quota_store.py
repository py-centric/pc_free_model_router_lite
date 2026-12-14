from __future__ import annotations

import time
from dataclasses import dataclass

import aiosqlite

from .domain import (
    DataTier,
    ProviderTier,
    QuotaSnapshot,
    QuotaStorePort,
)


@dataclass(frozen=True, slots=True)
class SQLiteQuotaStore(QuotaStorePort):
    db_path: str
    daily_limit: int = 100000

    async def _ensure_schema(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS quota (
                    provider TEXT PRIMARY KEY,
                    used_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_cents INTEGER NOT NULL DEFAULT 0,
                    daily_limit INTEGER NOT NULL DEFAULT 0,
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
                    return self.daily_limit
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
                VALUES (?, ?, ?, 'free', 'oss', ?)
                ON CONFLICT(provider) DO UPDATE SET
                    used_tokens = used_tokens + ?,
                    last_reset_day = CASE
                        WHEN last_reset_day != ? THEN ?
                        ELSE last_reset_day
                    END
                """,
                (provider, tokens, self.daily_limit, self._current_day(), tokens, self._current_day(), self._current_day()),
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
                        remaining_tokens=self.daily_limit,
                        used_tokens=0,
                        daily_limit=self.daily_limit,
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
