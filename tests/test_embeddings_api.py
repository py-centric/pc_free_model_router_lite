from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from pc_free_model_router_lite.domain import (
    ChatChunk,
    ChatResponse,
    DataTier,
    EmbeddingRequest,
    Message,
    ModelCapability,
    Provider,
    ProviderTier,
)
from pc_free_model_router_lite.embedding_engine import (
    BGE_SMALL_MODEL_ID,
    SOVEREIGN_MODEL_ID,
    LocalHashingEmbedder,
    SovereignEmbeddingEngine,
)
from pc_free_model_router_lite.fastapi_adapter import FastAPIAdapter, create_app
from pc_free_model_router_lite.registry import ProviderRegistry

BASE_TEXT = "the quick brown fox jumps over the lazy dog"
RELATED_TEXT = "a quick brown fox leaps over a lazy dog"
UNRELATED_TEXT = "quantum computers use qubits for parallel computation"


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class _StubRouter:
    """In-process router stub. Never touches the network."""

    async def select_provider(self, request):
        return None

    async def execute_with_failover(self, request):
        return ChatResponse(
            request_id="req-1",
            model=request.model,
            choices=[{"message": {"role": "assistant", "content": "Hi"}}],
            usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            provider="test-provider",
            cost_cents=0,
        )

    def execute_stream_with_failover(self, request):
        async def _gen():
            yield ChatChunk(
                request_id="req-1",
                model=request.model,
                choices=[{"delta": {"content": "Hi"}}],
            )

        return _gen()


def _chat_provider() -> Provider:
    return Provider(
        name="test-provider",
        tier=ProviderTier.FREE,
        data_tier=DataTier.OSS,
        capabilities=frozenset([ModelCapability.CHAT]),
        base_url="http://localhost:8080",
    )


@pytest.fixture
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def full_client():
    registry = ProviderRegistry([_chat_provider()])
    with TestClient(create_app(router=_StubRouter(), registry=registry)) as test_client:
        yield test_client


class TestEmbeddingsRoute:
    def test_single_string_input(self, client):
        response = client.post(
            "/v1/embeddings",
            json={"input": BASE_TEXT, "model": SOVEREIGN_MODEL_ID, "encoding_format": "float"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "list"
        assert body["model"] == SOVEREIGN_MODEL_ID
        assert len(body["data"]) == 1
        item = body["data"][0]
        assert item["object"] == "embedding"
        assert item["index"] == 0
        assert len(item["embedding"]) == 384
        assert all(isinstance(value, float) for value in item["embedding"])
        assert _norm(item["embedding"]) == pytest.approx(1.0, abs=1e-9)
        assert body["usage"]["prompt_tokens"] > 0
        assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"]

    def test_list_of_strings_input(self, client):
        texts = [BASE_TEXT, RELATED_TEXT, UNRELATED_TEXT]
        response = client.post("/v1/embeddings", json={"input": texts})
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "list"
        assert len(body["data"]) == 3
        for index, item in enumerate(body["data"]):
            assert item["object"] == "embedding"
            assert item["index"] == index
            assert len(item["embedding"]) == 384
            assert _norm(item["embedding"]) == pytest.approx(1.0, abs=1e-9)

    def test_default_model_when_omitted(self, client):
        response = client.post("/v1/embeddings", json={"input": "hello"})
        assert response.status_code == 200
        assert response.json()["model"] == SOVEREIGN_MODEL_ID

    def test_bge_alias_accepted(self, client):
        response = client.post(
            "/v1/embeddings", json={"input": "hello", "model": BGE_SMALL_MODEL_ID}
        )
        assert response.status_code == 200
        assert response.json()["model"] == BGE_SMALL_MODEL_ID

    def test_usage_token_accounting(self, client):
        response = client.post("/v1/embeddings", json={"input": ["abcdefgh", "x"]})
        assert response.status_code == 200
        assert response.json()["usage"] == {"prompt_tokens": 3, "total_tokens": 3}

    def test_deterministic_responses(self, client):
        payload = {"input": [BASE_TEXT, RELATED_TEXT]}
        first = client.post("/v1/embeddings", json=payload).json()
        second = client.post("/v1/embeddings", json=payload).json()
        assert first["data"] == second["data"]

    def test_cosine_ordering_via_api(self, client):
        texts = [BASE_TEXT, BASE_TEXT, RELATED_TEXT, UNRELATED_TEXT]
        response = client.post("/v1/embeddings", json={"input": texts})
        assert response.status_code == 200
        vectors = [item["embedding"] for item in response.json()["data"]]
        identical = _cosine(vectors[0], vectors[1])
        related = _cosine(vectors[0], vectors[2])
        unrelated = _cosine(vectors[0], vectors[3])
        assert identical == pytest.approx(1.0, abs=1e-9)
        assert identical > related > unrelated


class TestEmbeddingsValidation:
    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"input": ""},
            {"input": "   "},
            {"input": []},
            {"input": [""]},
            {"input": ["valid", "  "]},
            {"input": 123},
            {"input": [1, 2]},
            {"input": None},
            {"input": {"text": "hello"}},
            {"input": "hello", "encoding_format": "base64"},
            {"input": "hello", "model": 123},
        ],
    )
    def test_invalid_payload_returns_422(self, client, payload):
        response = client.post("/v1/embeddings", json=payload)
        assert response.status_code == 422
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert error["message"]

    def test_invalid_json_body(self, client):
        response = client.post(
            "/v1/embeddings",
            content="{not-json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422
        assert "error" in response.json()

    def test_non_object_body(self, client):
        response = client.post("/v1/embeddings", json=[1, 2])
        assert response.status_code == 422
        assert "error" in response.json()

    def test_unknown_model_returns_404(self, client):
        response = client.post(
            "/v1/embeddings", json={"input": "hello", "model": "no-such-model"}
        )
        assert response.status_code == 404
        error = response.json()["error"]
        assert error["code"] == "model_not_found"
        assert error["type"] == "invalid_request_error"


class TestCapabilityDiscovery:
    def test_health_advertises_embeddings(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert "embeddings" in body["capabilities"]

    def test_health_full_app_capabilities(self, full_client):
        body = full_client.get("/health").json()
        assert "chat" in body["capabilities"]
        assert "embeddings" in body["capabilities"]
        assert body["provider_count"] == 1

    def test_models_lists_embedding_models(self, client):
        response = client.get("/v1/models")
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "list"
        by_id = {item["id"]: item for item in body["data"]}
        for model_id in (SOVEREIGN_MODEL_ID, BGE_SMALL_MODEL_ID):
            assert model_id in by_id
            assert by_id[model_id]["object"] == "model"
            assert by_id[model_id]["capabilities"] == ["embeddings"]

    def test_models_includes_providers_with_capabilities(self, full_client):
        body = full_client.get("/v1/models").json()
        by_id = {item["id"]: item for item in body["data"]}
        assert "test-provider" in by_id
        assert by_id["test-provider"]["capabilities"] == ["chat"]
        assert SOVEREIGN_MODEL_ID in by_id


class TestChatRoutesRegression:
    def test_chat_completion_still_works(self, full_client):
        response = full_client.post(
            "/v1/chat/completions",
            json={"model": "test-model", "messages": [{"role": "user", "content": "Hello"}]},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"] == "Hi"
        assert body["usage"]["total_tokens"] == 8

    def test_chat_stream_still_works(self, full_client):
        response = full_client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
        assert response.status_code == 200
        assert "chat.completion.chunk" in response.text
        assert "data: [DONE]" in response.text

    def test_chat_without_router_returns_503(self, client):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "test-model", "messages": [{"role": "user", "content": "Hello"}]},
        )
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "service_unavailable"


class TestFastAPIAdapterEmbeddings:
    def test_handle_embeddings_with_injected_engine(self):
        engine = SovereignEmbeddingEngine(backend=LocalHashingEmbedder())
        adapter = FastAPIAdapter(embeddings=engine)
        request = EmbeddingRequest(model=SOVEREIGN_MODEL_ID, inputs=[BASE_TEXT, "x"])
        result = adapter.handle_embeddings(request)
        assert result.model == SOVEREIGN_MODEL_ID
        assert result.request_id == request.request_id
        assert len(result.embeddings) == 2
        assert all(len(vector) == 384 for vector in result.embeddings)
        assert result.usage == {"prompt_tokens": 11, "total_tokens": 11}

    def test_handle_embeddings_default_engine(self):
        adapter = FastAPIAdapter()
        result = adapter.handle_embeddings(EmbeddingRequest(model=SOVEREIGN_MODEL_ID, inputs=["hi"]))
        assert len(result.embeddings) == 1
        assert _norm(result.embeddings[0]) == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.asyncio
    async def test_chat_without_router_raises(self):
        adapter = FastAPIAdapter()
        from pc_free_model_router_lite.domain import ChatRequest

        request = ChatRequest(model="test", messages=[Message(role="user", content="Hello")])
        with pytest.raises(RuntimeError, match="Chat routing is not configured"):
            await adapter.handle_chat_completions(request)
