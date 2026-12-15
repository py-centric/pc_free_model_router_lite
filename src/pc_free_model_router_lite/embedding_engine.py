from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
import os
import re
from pathlib import Path
from typing import Any

from .ports import EmbeddingEnginePort

SOVEREIGN_MODEL_ID = "sovereign-embed-384"
BGE_SMALL_MODEL_ID = "bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384
SUPPORTED_MODEL_IDS = frozenset({SOVEREIGN_MODEL_ID, BGE_SMALL_MODEL_ID})
BGE_FASTEMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

_WORD_RE = re.compile(r"[a-z0-9]+")


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return list(vector)
    return [value / norm for value in vector]


def _feature_slot(feature: str, dimensions: int) -> tuple[int, float]:
    """Stable signed feature hash. Uses blake2b, never Python's salted hash()."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    sign = 1.0 if value & (1 << 63) else -1.0
    return value % dimensions, sign


@dataclasses.dataclass(frozen=True, slots=True)
class LocalHashingEmbedder:
    """Deterministic CPU-only hashing/n-gram embedder. Zero deps, zero network.

    Features are word unigrams, word bigrams and in-word character trigrams,
    signed-hashed into a fixed 384-dimensional space and L2-normalized.
    """

    model_id: str = SOVEREIGN_MODEL_ID
    dimensions: int = EMBEDDING_DIMENSIONS

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        words = _WORD_RE.findall(text.lower())
        features: list[tuple[str, float]] = [(word, 1.0) for word in words]
        features.extend((f"{left} {right}", 1.0) for left, right in itertools.pairwise(words))
        for word in words:
            features.extend((word[i : i + 3], 0.5) for i in range(max(len(word) - 2, 0)))
        for feature, weight in features:
            slot, sign = _feature_slot(feature, self.dimensions)
            vector[slot] += sign * weight
        return _l2_normalize(vector)


class FastEmbedBackend:
    """Optional ONNX backend via fastembed. Only used with a local model cache."""

    model_id: str = BGE_SMALL_MODEL_ID
    dimensions: int = EMBEDDING_DIMENSIONS

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        from fastembed import TextEmbedding

        kwargs: dict[str, Any] = {"model_name": BGE_FASTEMBED_MODEL_NAME}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        self._model = TextEmbedding(**kwargs)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(value) for value in vector] for vector in self._model.embed(texts)]


def fastembed_cache_dir() -> Path:
    configured = os.environ.get("FASTEMBED_CACHE_PATH")
    if configured:
        return Path(configured)
    return Path.home() / ".cache" / "fastembed"


def bge_model_cached(cache_dir: Path | None = None) -> bool:
    root = cache_dir if cache_dir is not None else fastembed_cache_dir()
    return any(root.glob("models--*bge-small-en-v1.5*/snapshots/*/*.onnx"))


def select_backend() -> EmbeddingEnginePort:
    """Pick the ONNX backend only when fastembed AND a cached model are present.

    Never downloads anything: any missing piece falls back to the local
    hashing embedder so the service works offline out of the box.
    """
    try:
        import fastembed  # noqa: F401
    except Exception:
        return LocalHashingEmbedder()
    cache_dir = fastembed_cache_dir()
    if not bge_model_cached(cache_dir):
        return LocalHashingEmbedder()
    try:
        return FastEmbedBackend(cache_dir=cache_dir)
    except Exception:
        return LocalHashingEmbedder()


@dataclasses.dataclass(frozen=True, slots=True)
class SovereignEmbeddingEngine:
    """Sovereign embedding facade: local-first, optional ONNX upgrade path."""

    backend: EmbeddingEnginePort = dataclasses.field(default_factory=select_backend)

    @property
    def model_id(self) -> str:
        return self.backend.model_id

    @property
    def dimensions(self) -> int:
        return self.backend.dimensions

    def resolve_model(self, model: str) -> str:
        if model not in SUPPORTED_MODEL_IDS:
            raise ValueError(f"Unknown embedding model: {model}")
        return model

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_l2_normalize(vector) for vector in self.backend.embed(texts)]
