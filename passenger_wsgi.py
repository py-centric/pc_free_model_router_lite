import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pc_free_model_router_lite.config_adapter import ConfigTOMLAdapter
from src.pc_free_model_router_lite.failover_engine import FailoverEngine
from src.pc_free_model_router_lite.pii_guard import FernetPIIGuard
from src.pc_free_model_router_lite.registry import ProviderRegistry
from src.pc_free_model_router_lite.quota_tracker import QuotaTracker
from src.pc_free_model_router_lite.router_core import RouterCore
from src.pc_free_model_router_lite.quota_store import SQLiteQuotaStore
from src.pc_free_model_router_lite.domain import ChatRequest, DataTier, Message

_config = None
_router = None
_quota = None
_registry = None


def _get_router():
    global _config, _router, _quota, _registry
    if _router is not None:
        return _router, _quota, _registry

    config_path = os.environ.get("PC_ROUTER_CONFIG", "config.toml")
    _config = ConfigTOMLAdapter(config_path)
    providers = _config.get_providers()
    _registry = ProviderRegistry(providers)
    store = SQLiteQuotaStore(_config.get_db_path())
    guard = FernetPIIGuard(_config.get_encryption_key())
    _quota = QuotaTracker(store=store, guard=guard)
    failover = FailoverEngine()
    _router = RouterCore(registry=_registry, quota=_quota, failover=failover, guard=guard)
    return _router, _quota, _registry


def application(environ, start_response):
    router, _, _ = _get_router()

    path = environ.get("PATH_INFO", "")
    method = environ.get("REQUEST_METHOD", "")

    if path == "/v1/chat/completions" and method == "POST":
        return _handle_chat_completions(environ, start_response, router)
    elif path == "/v1/models" and method == "GET":
        return _handle_models(environ, start_response)
    elif path == "/health" and method == "GET":
        return _handle_health(environ, start_response)

    start_response("404 Not Found", [("Content-Type", "application/json")])
    return [b'{"error": "Not found"}']


def _handle_chat_completions(environ, start_response, router):
    import json

    try:
        content_length = int(environ.get("CONTENT_LENGTH", 0))
        body = environ["wsgi.input"].read(content_length).decode("utf-8")
        data = json.loads(body)

        messages = [Message(role=m["role"], content=m["content"]) for m in data.get("messages", [])]
        request = ChatRequest(
            model=data.get("model", "gpt-3.5-turbo"),
            messages=messages,
            max_tokens=data.get("max_tokens"),
            temperature=data.get("temperature"),
            top_p=data.get("top_p"),
            stream=data.get("stream", False),
            data_tier=DataTier.OSS,
        )

        import asyncio

        if request.stream:
            async def run_stream():
                chunks = []
                async for chunk in router.execute_stream_with_failover(request):
                    chunks.append(chunk)
                return chunks

            chunks = asyncio.run(run_stream())

            def generate():
                for chunk in chunks:
                    yield f"data: {json.dumps({'id': chunk.request_id, 'object': 'chat.completion.chunk', 'model': chunk.model, 'choices': chunk.choices})}\n\n"
                yield "data: [DONE]\n\n"

            start_response("200 OK", [("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache")])
            return [chunk.encode("utf-8") for chunk in generate()]

        else:
            result = asyncio.run(router.execute_with_failover(request))
            response = {
                "id": result.request_id,
                "object": "chat.completion",
                "model": result.model,
                "choices": result.choices,
                "usage": result.usage,
            }
            response_body = json.dumps(response).encode("utf-8")
            start_response("200 OK", [("Content-Type", "application/json"), ("Content-Length", str(len(response_body)))])
            return [response_body]

    except Exception as e:
        error_body = json.dumps({"error": str(e)}).encode("utf-8")
        start_response("500 Internal Server Error", [("Content-Type", "application/json"), ("Content-Length", str(len(error_body)))])
        return [error_body]


def _handle_models(environ, start_response):
    import json

    _, _, registry = _get_router()
    providers = registry.list_all()
    response = {"object": "list", "data": [{"id": p.name, "object": "model", "owned_by": p.name} for p in providers]}
    response_body = json.dumps(response).encode("utf-8")
    start_response("200 OK", [("Content-Type", "application/json"), ("Content-Length", str(len(response_body)))])
    return [response_body]


def _handle_health(environ, start_response):
    import json

    response_body = json.dumps({"status": "ok"}).encode("utf-8")
    start_response("200 OK", [("Content-Type", "application/json"), ("Content-Length", str(len(response_body)))])
    return [response_body]