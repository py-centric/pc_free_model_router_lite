from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
import secrets
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from .domain import WPApiPort
from .http_provider import _build_request, _fetch_response, _validate_http_url


@dataclass(frozen=True, slots=True)
class WPRESTAdapter(WPApiPort):
    base_url: str
    username: str
    app_password: str

    def _auth_header(self) -> str:
        creds = f"{self.username}:{self.app_password}"
        return f"Basic {base64.b64encode(creds.encode()).decode()}"

    async def posts(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        url = f"{self.base_url.rstrip('/')}/wp-json/wp/v2/posts"
        params = urllib.parse.urlencode(args)
        full_url = f"{url}?{params}"
        req = _build_request(full_url, {"Authorization": self._auth_header()})
        status, body = await _fetch_response(req, 30)
        if status != 200:
            raise RuntimeError(f"HTTP {status}")
        return json.loads(body.decode("utf-8"))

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
        _validate_http_url(url)
        status, body = await _fetch_response(req, 60)
        if status != 200:
            raise RuntimeError(f"HTTP {status}")
        return json.loads(body.decode("utf-8"))