from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from .domain import (
    ConfigPort,
    DataTier,
    ModelCapability,
    Provider,
    ProviderTier,
)


@dataclass(frozen=True, slots=True)
class ConfigTOMLAdapter(ConfigPort):
    config_path: str
    _config: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._config is not None:
            return self._config
        import tomllib

        with open(self.config_path, "rb") as f:
            config = tomllib.load(f)
        object.__setattr__(self, "_config", config)
        return config

    def get_providers(self) -> list[Provider]:
        config = self._load()
        providers = []
        for p in config.get("providers", []):
            capabilities = frozenset(ModelCapability(c) for c in p.get("capabilities", ["chat"]))
            providers.append(
                Provider(
                    name=p["name"],
                    tier=ProviderTier(p.get("tier", "free")),
                    data_tier=DataTier(p.get("data_tier", "oss")),
                    capabilities=capabilities,
                    base_url=p["base_url"],
                    api_key_env=p.get("api_key_env"),
                    max_tokens=p.get("max_tokens", 4096),
                    cost_per_1k_tokens_cents=p.get("cost_per_1k_tokens_cents", 0),
                    daily_quota_tokens=p.get("daily_quota_tokens", 100000),
                )
            )
        return providers

    def get_encryption_key(self) -> bytes:
        config = self._load()
        key_b64 = config.get("encryption_key")
        if key_b64:
            return base64.urlsafe_b64decode(key_b64)
        passphrase = config.get("encryption_passphrase", "default-passphrase-change-me")
        salt = config.get("encryption_salt", b"pc-free-router-salt")
        if isinstance(salt, str):
            salt = salt.encode()
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
        )
        return kdf.derive(passphrase.encode())

    def get_db_path(self) -> str:
        config = self._load()
        return config.get("db_path", "data/router.db")

    def get_wp_config(self) -> dict[str, Any] | None:
        config = self._load()
        return config.get("wordpress")