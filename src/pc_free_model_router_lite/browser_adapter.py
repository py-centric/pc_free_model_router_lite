from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from .domain import BrowserPort
from .http_provider import _build_request, _fetch_response

if TYPE_CHECKING:
    from playwright.async_api import async_playwright  # type: ignore


@dataclass(frozen=True, slots=True)
class PlaywrightBrowserAdapter(BrowserPort):
    _browser: Any = None
    _page: Any = None

    async def goto(self, url: str) -> Any:
        from .http_provider import _validate_http_url

        _validate_http_url(url)
        try:
            from playwright.async_api import async_playwright  # type: ignore
        except ImportError:
            loop = asyncio.get_event_loop()
            req = _build_request(url, {"User-Agent": "Mozilla/5.0"})
            status, body = await _fetch_response(req, 30)
            if status != 200:
                raise RuntimeError(f"HTTP {status}")
            return body.decode("utf-8")

        playwright = await async_playwright().start()
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.goto(url, wait_until="networkidle")
        object.__setattr__(self, "_browser", browser)
        object.__setattr__(self, "_page", page)
        return page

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