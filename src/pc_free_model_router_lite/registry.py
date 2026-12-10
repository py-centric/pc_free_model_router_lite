from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .domain import DataTier, Provider
from .ports import ProviderRegistryPort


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