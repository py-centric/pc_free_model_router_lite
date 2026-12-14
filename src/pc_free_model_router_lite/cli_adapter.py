from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from .domain import (
    BrowserPort,
    ChatRequest,
    CLICommandPort,
    DataTier,
    JSONOutput,
    Message,
    ScrapeJob,
    ScrapeResult,
    WPApiPort,
)
from .ports import ProviderRegistryPort, QuotaTrackerPort, RouterCorePort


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

        async def run() -> Any:
            if self.router is None:
                raise RuntimeError("Router not configured")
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
        if self.registry is None:
            return {"ok": False, "data": None, "error": "Registry not configured"}
        quota = self.quota
        if quota is None:
            return {"ok": False, "data": None, "error": "Quota tracker not configured"}

        if not args:
            providers = self.registry.list_all()
        else:
            provider = self.registry.get(args[0])
            providers = [provider] if provider else []

        async def run() -> list[dict[str, Any]]:
            results = []
            for p in providers:
                snap = await quota.get_status(p.name)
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
        if self.registry is None:
            return {"ok": False, "data": None, "error": "Registry not configured"}

        data_tier = DataTier.OSS
        if args and args[0] in ("oss", "proprietary"):
            data_tier = DataTier(args[0])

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
        if len(args) < 2:
            return {"ok": False, "data": None, "error": "Usage: scrape <url> <selector> [--data-tier oss|proprietary]"}

        url = args[0]
        selector = args[1]
        data_tier = DataTier.OSS
        if "--data-tier" in args:
            idx = args.index("--data-tier")
            if idx + 1 < len(args):
                data_tier = DataTier(args[idx + 1])

        browser = self.browser
        if browser is None:
            return {"ok": False, "data": None, "error": "Browser not configured"}

        job = ScrapeJob(url=url, selector=selector, data_tier=data_tier)

        async def run() -> ScrapeResult:
            await browser.goto(job.url)
            data = await browser.extract(job.selector)
            await browser.close()
            return ScrapeResult(job_id=job.job_id, url=job.url, data=data, data_tier=job.data_tier)

        result = asyncio.run(run())
        return {"ok": True, "data": {"job_id": result.job_id, "url": result.url, "data": result.data}, "error": None}

    def _cmd_wp(self, args: list[str]) -> JSONOutput:
        if not args:
            return {"ok": False, "data": None, "error": "Usage: wp <posts|media> [args...]"}

        subcmd = args[0]
        subargs = args[1:]

        wp = self.wp
        if wp is None:
            return {"ok": False, "data": None, "error": "WordPress not configured"}

        async def run() -> Any:
            if subcmd == "posts":
                return await wp.posts({"per_page": 10, **dict(arg.split("=") for arg in subargs if "=" in arg)})
            elif subcmd == "media":
                if len(subargs) < 2:
                    raise ValueError("Usage: wp media <file_path> <alt_text>")
                return await wp.media_upload(subargs[0], subargs[1])
            else:
                raise ValueError(f"Unknown wp subcommand: {subcmd}")

        return {"ok": True, "data": asyncio.run(run()), "error": None}

    def _cmd_reset(self, args: list[str]) -> JSONOutput:
        if not args:
            return {"ok": False, "data": None, "error": "Usage: reset <provider>"}

        provider = args[0]

        quota = self.quota
        if quota is None:
            return {"ok": False, "data": None, "error": "Quota tracker not configured"}

        async def run() -> None:
            await quota.store.reset_daily(provider)

        asyncio.run(run())
        return {"ok": True, "data": {"provider": provider, "reset": True}, "error": None}