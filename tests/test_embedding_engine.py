from __future__ import annotations

import math
import sys
import types

import pytest

from pc_free_model_router_lite.embedding_engine import (
    BGE_SMALL_MODEL_ID,
    EMBEDDING_DIMENSIONS,
    SOVEREIGN_MODEL_ID,
    SUPPORTED_MODEL_IDS,
    FastEmbedBackend,
    LocalHashingEmbedder,
    SovereignEmbeddingEngine,
    bge_model_cached,
    select_backend,
)

BASE_TEXT = "the quick brown fox jumps over the lazy dog"
RELATED_TEXT = "a quick brown fox leaps over a lazy dog"
UNRELATED_TEXT = "quantum computers use qubits for parallel computation"


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _install_fake_fastembed(monkeypatch, embed_fn=None, init_error=None):
    module = types.ModuleType("fastembed")

    class FakeTextEmbedding:
        def __init__(self, model_name=None, cache_dir=None):
            if init_error is not None:
                raise init_error
            self.model_name = model_name
            self.cache_dir = cache_dir

        def embed(self, texts):
            if embed_fn is not None:
                return embed_fn(texts)
            return [[1.0] * EMBEDDING_DIMENSIONS for _ in texts]

    module.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)
    return module


def _make_bge_cache(tmp_path):
    snapshot = tmp_path / "models--Qdrant--bge-small-en-v1.5-onnx" / "snapshots" / "rev123"
    snapshot.mkdir(parents=True)
    (snapshot / "model.onnx").write_bytes(b"fake-onnx-weights")
    return tmp_path


class TestLocalHashingEmbedder:
    def test_dimensions_and_unit_norm(self):
        embedder = LocalHashingEmbedder()
        vectors = embedder.embed([BASE_TEXT, "hello", "a", "one two three four five"])
        assert len(vectors) == 4
        for vector in vectors:
            assert len(vector) == EMBEDDING_DIMENSIONS == 384
            assert all(isinstance(value, float) for value in vector)
            assert _norm(vector) == pytest.approx(1.0, abs=1e-9)

    def test_deterministic_across_instances(self):
        first = LocalHashingEmbedder().embed([BASE_TEXT])[0]
        second = LocalHashingEmbedder().embed([BASE_TEXT])[0]
        assert first == second

    def test_empty_text_returns_zero_vector(self):
        embedder = LocalHashingEmbedder()
        for text in ("", "   ", "!?.,"):
            vector = embedder.embed([text])[0]
            assert vector == [0.0] * EMBEDDING_DIMENSIONS

    def test_empty_batch(self):
        assert LocalHashingEmbedder().embed([]) == []

    def test_identical_texts_cosine_one(self):
        embedder = LocalHashingEmbedder()
        left, right = embedder.embed([BASE_TEXT, BASE_TEXT])
        assert _cosine(left, right) == pytest.approx(1.0, abs=1e-9)

    def test_cosine_ordering(self):
        embedder = LocalHashingEmbedder()
        base, identical, related, unrelated = embedder.embed(
            [BASE_TEXT, BASE_TEXT, RELATED_TEXT, UNRELATED_TEXT]
        )
        identical_score = _cosine(base, identical)
        related_score = _cosine(base, related)
        unrelated_score = _cosine(base, unrelated)
        assert identical_score > related_score > unrelated_score

    def test_case_insensitive(self):
        embedder = LocalHashingEmbedder()
        lower, upper = embedder.embed(["Hello World", "hello world"])
        assert _cosine(lower, upper) == pytest.approx(1.0, abs=1e-9)

    def test_unicode_and_punctuation(self):
        embedder = LocalHashingEmbedder()
        vector = embedder.embed(["Café münchen, 日本語! Hello, world."])[0]
        assert len(vector) == EMBEDDING_DIMENSIONS
        assert _norm(vector) == pytest.approx(1.0, abs=1e-9)

    def test_long_text_unit_norm(self):
        embedder = LocalHashingEmbedder()
        text = "sovereign embeddings " * 2000
        vector = embedder.embed([text])[0]
        assert _norm(vector) == pytest.approx(1.0, abs=1e-9)

    def test_batch_matches_single(self):
        embedder = LocalHashingEmbedder()
        batch = embedder.embed([BASE_TEXT, RELATED_TEXT])
        singles = [embedder.embed([BASE_TEXT])[0], embedder.embed([RELATED_TEXT])[0]]
        assert batch == singles


class TestSovereignEmbeddingEngine:
    def test_default_backend_is_local_offline(self, monkeypatch, tmp_path):
        monkeypatch.setitem(sys.modules, "fastembed", None)
        monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))
        engine = SovereignEmbeddingEngine()
        assert isinstance(engine.backend, LocalHashingEmbedder)
        assert engine.model_id == SOVEREIGN_MODEL_ID
        assert engine.dimensions == EMBEDDING_DIMENSIONS

    def test_embed_unit_norm(self, monkeypatch, tmp_path):
        monkeypatch.setitem(sys.modules, "fastembed", None)
        monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))
        engine = SovereignEmbeddingEngine()
        vectors = engine.embed([BASE_TEXT, RELATED_TEXT])
        for vector in vectors:
            assert len(vector) == 384
            assert _norm(vector) == pytest.approx(1.0, abs=1e-9)

    def test_resolve_model_known_ids(self):
        engine = SovereignEmbeddingEngine(backend=LocalHashingEmbedder())
        assert engine.resolve_model(SOVEREIGN_MODEL_ID) == SOVEREIGN_MODEL_ID
        assert engine.resolve_model(BGE_SMALL_MODEL_ID) == BGE_SMALL_MODEL_ID

    def test_resolve_model_unknown_raises(self):
        engine = SovereignEmbeddingEngine(backend=LocalHashingEmbedder())
        with pytest.raises(ValueError, match="Unknown embedding model"):
            engine.resolve_model("text-embedding-9000")

    def test_supported_model_ids(self):
        assert SUPPORTED_MODEL_IDS == {SOVEREIGN_MODEL_ID, BGE_SMALL_MODEL_ID}

    def test_embed_normalizes_backend_vectors(self):
        class NonUnitBackend:
            model_id = SOVEREIGN_MODEL_ID
            dimensions = EMBEDDING_DIMENSIONS

            def embed(self, texts):
                return [[2.0] * EMBEDDING_DIMENSIONS for _ in texts]

        engine = SovereignEmbeddingEngine(backend=NonUnitBackend())
        vector = engine.embed(["hello"])[0]
        assert _norm(vector) == pytest.approx(1.0, abs=1e-9)


class TestFastEmbedSelection:
    def test_cached_fastembed_selected(self, monkeypatch, tmp_path):
        _install_fake_fastembed(monkeypatch)
        cache_dir = _make_bge_cache(tmp_path)
        monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(cache_dir))
        backend = select_backend()
        assert isinstance(backend, FastEmbedBackend)
        assert backend.model_id == BGE_SMALL_MODEL_ID
        assert backend.dimensions == EMBEDDING_DIMENSIONS
        engine = SovereignEmbeddingEngine()
        assert engine.model_id == BGE_SMALL_MODEL_ID
        vector = engine.embed(["hello"])[0]
        assert len(vector) == EMBEDDING_DIMENSIONS
        assert _norm(vector) == pytest.approx(1.0, abs=1e-9)

    def test_fastembed_without_cache_falls_back(self, monkeypatch, tmp_path):
        _install_fake_fastembed(monkeypatch)
        monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))
        assert isinstance(select_backend(), LocalHashingEmbedder)

    def test_fastembed_not_installed_falls_back(self, monkeypatch, tmp_path):
        monkeypatch.setitem(sys.modules, "fastembed", None)
        monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))
        assert isinstance(select_backend(), LocalHashingEmbedder)

    def test_fastembed_init_error_falls_back(self, monkeypatch, tmp_path):
        _install_fake_fastembed(monkeypatch, init_error=RuntimeError("onnxruntime missing"))
        cache_dir = _make_bge_cache(tmp_path)
        monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(cache_dir))
        assert isinstance(select_backend(), LocalHashingEmbedder)

    def test_bge_model_cached_detection(self, tmp_path):
        assert bge_model_cached(tmp_path) is False
        cache_dir = _make_bge_cache(tmp_path)
        assert bge_model_cached(cache_dir) is True

    def test_fastembed_backend_float_conversion(self, monkeypatch, tmp_path):
        _install_fake_fastembed(
            monkeypatch,
            embed_fn=lambda texts: [[1] * EMBEDDING_DIMENSIONS for _ in texts],
        )
        cache_dir = _make_bge_cache(tmp_path)
        monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(cache_dir))
        backend = FastEmbedBackend(cache_dir=cache_dir)
        vector = backend.embed(["hello"])[0]
        assert all(isinstance(value, float) for value in vector)
