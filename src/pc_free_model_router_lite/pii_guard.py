from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from .domain import ChatRequest, DataTier
from .ports import PIIGuardPort


@dataclass(frozen=True, slots=True)
class FernetPIIGuard(PIIGuardPort):
    key: bytes

    def __post_init__(self) -> None:
        if len(self.key) != 32:
            raise ValueError("Fernet key must be 32 bytes")

    @property
    def _fernet(self) -> Fernet:
        return Fernet(base64.urlsafe_b64encode(self.key))

    def classify(self, text: str) -> str:
        proprietary_markers = [
            "internal",
            "confidential",
            "proprietary",
            "secret",
            "private",
            "password",
            "api_key",
            "token",
            "credential",
        ]
        text_lower = text.lower()
        for marker in proprietary_markers:
            if marker in text_lower:
                return DataTier.PROPRIETARY.value
        return DataTier.OSS.value

    def encrypt(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode()).decode()

    def decrypt(self, ciphertext: str) -> str:
        return self._fernet.decrypt(ciphertext.encode()).decode()

    def blind_index(self, plaintext: str) -> str:
        return hashlib.sha256(plaintext.encode()).hexdigest()[:16]

    def validate_data_tier(self, request: ChatRequest) -> bool:
        for msg in request.messages:
            classification = self.classify(msg.content)
            if request.data_tier == DataTier.PROPRIETARY and classification == DataTier.OSS.value:
                return False
            if request.data_tier == DataTier.OSS and classification == DataTier.PROPRIETARY.value:
                return False
        return True