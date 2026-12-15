from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, field_validator

from .domain import (
    ChatChunk,
    ChatRequest,
    ChatResponse,
    DataTier,
    EmbeddingRequest,
    EmbeddingResponse,
    Message,
)
from .embedding_engine import (
    BGE_SMALL_MODEL_ID,
    SOVEREIGN_MODEL_ID,
    SUPPORTED_MODEL_IDS,
    SovereignEmbeddingEngine,
)
from .ports import EmbeddingEnginePort, HTTPRequestPort, ProviderRegistryPort, RouterCorePort


@dataclass(frozen=True, slots=True)
class FastAPIAdapter(HTTPRequestPort):
    router: RouterCorePort | None = None
    embeddings: EmbeddingEnginePort | None = None

    async def handle_chat_completions(self, request: ChatRequest) -> ChatResponse:
        if self.router is None:
            raise RuntimeError("Chat routing is not configured")
        return await self.router.execute_with_failover(request)

    def handle_stream_chat(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        if self.router is None:
            raise RuntimeError("Chat routing is not configured")
        router = self.router

        async def _stream() -> AsyncIterator[ChatChunk]:
            async for chunk in router.execute_stream_with_failover(request):
                yield chunk

        return _stream()

    def handle_embeddings(self, request: EmbeddingRequest) -> EmbeddingResponse:
        engine = self.embeddings if self.embeddings is not None else SovereignEmbeddingEngine()
        vectors = engine.embed(request.inputs)
        tokens = request.estimated_tokens()
        return EmbeddingResponse(
            request_id=request.request_id,
            model=request.model,
            embeddings=vectors,
            usage={"prompt_tokens": tokens, "total_tokens": tokens},
        )


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False


class EmbeddingsRequest(BaseModel):
    input: str | list[str]
    model: str = SOVEREIGN_MODEL_ID
    encoding_format: str = "float"

    @field_validator("input")
    @classmethod
    def _input_not_empty(cls, value: str | list[str]) -> str | list[str]:
        texts = [value] if isinstance(value, str) else value
        if not texts:
            raise ValueError("input must be a non-empty string or list of strings")
        for item in texts:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("each input string must be non-empty")
        return value

    @field_validator("encoding_format")
    @classmethod
    def _float_only(cls, value: str) -> str:
        if value != "float":
            raise ValueError("only encoding_format='float' is supported")
        return value


def _error_response(status: int, message: str, *, code: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": None,
                "code": code,
            }
        },
    )


def create_app(
    router: RouterCorePort | None = None,
    registry: ProviderRegistryPort | None = None,
    embedding_engine: SovereignEmbeddingEngine | None = None,
) -> FastAPI:
    """Build the OpenAI-compatible FastAPI app: chat failover plus sovereign embeddings."""
    engine = embedding_engine if embedding_engine is not None else SovereignEmbeddingEngine()
    adapter = FastAPIAdapter(router=router, embeddings=engine)
    app = FastAPI(title="pc-free-router", version="0.1.0")

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0]
        location = ".".join(str(part) for part in first.get("loc", ()))
        message = f"Invalid request at '{location}': {first.get('msg', 'validation error')}"
        return _error_response(422, message, code="invalid_request_error")

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        if router is None:
            return _error_response(503, "Chat routing is not configured", code="service_unavailable")
        messages = [Message(role=m["role"], content=m["content"]) for m in req.messages]
        chat_req = ChatRequest(
            model=req.model,
            messages=messages,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            stream=req.stream,
            data_tier=DataTier.OSS,
        )

        if req.stream:

            async def stream_gen() -> AsyncIterator[str]:
                async for chunk in adapter.handle_stream_chat(chat_req):
                    payload = {
                        "id": chunk.request_id,
                        "object": "chat.completion.chunk",
                        "model": chunk.model,
                        "choices": chunk.choices,
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(stream_gen(), media_type="text/event-stream")

        result = await adapter.handle_chat_completions(chat_req)
        return {
            "id": result.request_id,
            "object": "chat.completion",
            "model": result.model,
            "choices": result.choices,
            "usage": result.usage,
        }

    @app.post("/v1/embeddings")
    async def embeddings(req: EmbeddingsRequest) -> Any:
        if req.model not in SUPPORTED_MODEL_IDS:
            return _error_response(
                404, f"Model '{req.model}' does not exist", code="model_not_found"
            )
        texts = [req.input] if isinstance(req.input, str) else list(req.input)
        result = adapter.handle_embeddings(
            EmbeddingRequest(model=req.model, inputs=texts, encoding_format=req.encoding_format)
        )
        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in enumerate(result.embeddings)
            ],
            "model": result.model,
            "usage": result.usage,
        }

    @app.get("/health")
    async def health() -> dict[str, Any]:
        providers = registry.list_all() if registry is not None else []
        capabilities = ["chat", "embeddings"] if router is not None else ["embeddings"]
        return {
            "status": "ok",
            "service": "pc_free_model_router_lite",
            "provider_count": len(providers),
            "capabilities": capabilities,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        data: list[dict[str, Any]] = []
        if registry is not None:
            for provider in registry.list_all():
                data.append(
                    {
                        "id": provider.name,
                        "object": "model",
                        "owned_by": provider.name,
                        "capabilities": sorted(cap.value for cap in provider.capabilities),
                    }
                )
        for model_id in (SOVEREIGN_MODEL_ID, BGE_SMALL_MODEL_ID):
            data.append(
                {
                    "id": model_id,
                    "object": "model",
                    "owned_by": "pycentric",
                    "capabilities": ["embeddings"],
                }
            )
        return {"object": "list", "data": data}

    return app
