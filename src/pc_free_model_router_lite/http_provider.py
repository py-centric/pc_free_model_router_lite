from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from .domain import (
    ChatChunk,
    ChatRequest,
    Provider,
    ProviderPort,
)
from .quota_store import SQLiteQuotaStore


def _validate_http_url(url: str) -> None:
    import urllib.parse

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Only http/https schemes allowed: {url}")


def _build_request(url: str, headers: dict[str, str], data: bytes | None = None, method: str = "GET") -> urllib.request.Request:
    _validate_http_url(url)
    return urllib.request.Request(url, data=data, headers=headers, method=method)


async def _fetch_response(req: urllib.request.Request, timeout: int) -> tuple[int, bytes]:
    loop = asyncio.get_event_loop()
    resp = await loop.run_in_executor(None, lambda: urllib.request.urlopen(req, timeout=timeout))  # nosec: URL validated by _build_request
    body = await loop.run_in_executor(None, resp.read)
    return resp.status, body


async def _read_stream_lines(resp) -> AsyncIterator[str]:
    loop = asyncio.get_event_loop()
    while True:
        line = await loop.run_in_executor(None, resp.readline)
        if not line:
            break
        yield line.decode("utf-8")


_read_lines = _read_stream_lines


@dataclass(frozen=True, slots=True)
class HTTPProviderAdapter(ProviderPort):
    provider: Provider
    timeout: int = 30

    def chat_completions(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        url = f"{self.provider.base_url.rstrip('/')}/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.provider.api_key_env:
            api_key = os.environ.get(self.provider.api_key_env)
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        payload = self._build_payload(request)
        data = json.dumps(payload).encode("utf-8")
        req = _build_request(url, headers, data, "POST")

        async def _stream_chunks() -> AsyncIterator[ChatChunk]:
            try:
                status, body = await _fetch_response(req, self.timeout)
                if status != 200:
                    raise RuntimeError(f"HTTP {status}: {body.decode('utf-8')}")

                resp = await asyncio.get_event_loop().run_in_executor(None, lambda: urllib.request.urlopen(req, timeout=self.timeout))  # nosec: URL validated by _build_request
                async for line in _read_stream_lines(resp):
                    chunk = self._parse_chunk_line(line, request)
                    if chunk:
                        yield chunk
            except urllib.error.HTTPError as e:
                error_body = e.read().decode("utf-8")
                raise RuntimeError(f"HTTP {e.code}: {error_body}") from e
            except Exception as exc:
                raise RuntimeError(f"Request failed: {exc}") from exc

        return _stream_chunks()

    def _build_payload(self, request: ChatRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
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
        return {k: v for k, v in payload.items() if v is not None}

    def _parse_chunk_line(self, line: str, request: ChatRequest) -> ChatChunk | None:
        line = line.strip()
        if not line or line == "data: [DONE]":
            return None
        line = line.removeprefix("data: ")
        try:
            chunk_data = json.loads(line)
            choices = chunk_data.get("choices", [])
            if not choices:
                return None
            return ChatChunk(
                request_id=request.request_id,
                model=chunk_data.get("model", request.model),
                choices=choices,
                usage=chunk_data.get("usage"),
            )
        except json.JSONDecodeError:
            return None

    async def _read_lines(self, resp) -> AsyncIterator[str]:
        """Backwards compatibility alias for _read_stream_lines."""
        async for line in _read_stream_lines(resp):
            yield line

    async def health_check(self) -> bool:
        try:
            url = f"{self.provider.base_url.rstrip('/')}/v1/models"
            headers = {}
            if self.provider.api_key_env:
                api_key = os.environ.get(self.provider.api_key_env)
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
            req = _build_request(url, headers)
            status, _ = await _fetch_response(req, 10)
            return status == 200
        except Exception:
            return False