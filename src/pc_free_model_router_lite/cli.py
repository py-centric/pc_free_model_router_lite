from __future__ import annotations

import json
import sys
from typing import Any

import typer

from .browser_adapter import PlaywrightBrowserAdapter
from .cli_adapter import TyperCLIAdapter
from .config_adapter import ConfigTOMLAdapter
from .domain import DataTier
from .failover_engine import FailoverEngine
from .pii_guard import FernetPIIGuard
from .quota_store import SQLiteQuotaStore
from .quota_tracker import QuotaTracker
from .registry import ProviderRegistry
from .router_core import RouterCore
from .wp_adapter import WPRESTAdapter

app = typer.Typer(
    name="pc-free-router",
    help="PyCentric Free Model Router - Quota-aware multi-LLM failover router",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)


def _load_config(config_path: str) -> ConfigTOMLAdapter:
    return ConfigTOMLAdapter(config_path)


def _build_router(config: ConfigTOMLAdapter) -> tuple[RouterCore, QuotaTracker, ProviderRegistry]:
    providers = config.get_providers()
    registry = ProviderRegistry(providers)
    store = SQLiteQuotaStore(config.get_db_path())
    guard = FernetPIIGuard(config.get_encryption_key())
    quota = QuotaTracker(store=store, guard=guard)
    failover = FailoverEngine()
    router = RouterCore(registry=registry, quota=quota, failover=failover, guard=guard)
    return router, quota, registry


def _build_wp(config: ConfigTOMLAdapter) -> WPRESTAdapter | None:
    wp_config = config.get_wp_config()
    if not wp_config:
        return None
    return WPRESTAdapter(
        base_url=wp_config["base_url"],
        username=wp_config["username"],
        app_password=wp_config["app_password"],
    )


def _build_browser() -> PlaywrightBrowserAdapter:
    return PlaywrightBrowserAdapter()


def _print_json(data: Any) -> None:
    json.dump(data, sys.stdout, separators=(",", ":"), ensure_ascii=False)
    sys.stdout.write("\n")
    sys.stdout.flush()


@app.command()
def chat(
    model: str = typer.Argument(..., help="Model name to use"),
    message: str = typer.Argument(..., help="Message to send"),
    data_tier: DataTier = typer.Option(DataTier.OSS, "--data-tier", help="Data tier: oss or proprietary"),
    config: str = typer.Option("config.toml", "--config", "-c", help="Path to config file"),
) -> None:
    """Send a chat completion request."""
    cfg = _load_config(config)
    router, _, _ = _build_router(cfg)
    cli = TyperCLIAdapter(router=router, quota=None, registry=None)
    result = cli.execute(["chat", model, message, "--data-tier", data_tier.value])
    _print_json(result)


@app.command()
def quota(
    provider: str | None = typer.Argument(None, help="Provider name (optional, shows all if omitted)"),
    config: str = typer.Option("config.toml", "--config", "-c", help="Path to config file"),
) -> None:
    """Show quota status for providers."""
    cfg = _load_config(config)
    _, quota, registry = _build_router(cfg)
    cli = TyperCLIAdapter(router=None, quota=quota, registry=registry)
    args = [provider] if provider else []
    result = cli.execute(["quota", *args])
    _print_json(result)


@app.command()
def providers(
    data_tier: DataTier = typer.Argument(DataTier.OSS, help="Data tier to filter: oss or proprietary"),
    config: str = typer.Option("config.toml", "--config", "-c", help="Path to config file"),
) -> None:
    """List available providers."""
    cfg = _load_config(config)
    _, _, registry = _build_router(cfg)
    cli = TyperCLIAdapter(router=None, quota=None, registry=registry)
    result = cli.execute(["providers", data_tier.value])
    _print_json(result)


@app.command()
def scrape(
    url: str = typer.Argument(..., help="URL to scrape"),
    selector: str = typer.Argument(..., help="CSS selector to extract"),
    data_tier: DataTier = typer.Option(DataTier.OSS, "--data-tier", help="Data tier: oss or proprietary"),
    config: str = typer.Option("config.toml", "--config", "-c", help="Path to config file"),
) -> None:
    """Scrape a web page."""
    cfg = _load_config(config)
    _, _, registry = _build_router(cfg)
    browser = _build_browser()
    cli = TyperCLIAdapter(router=None, quota=None, registry=registry, browser=browser)
    result = cli.execute(["scrape", url, selector, "--data-tier", data_tier.value])
    _print_json(result)


@app.command()
def wp(
    subcommand: str = typer.Argument(..., help="Subcommand: posts or media"),
    args: list[str] = typer.Argument(..., help="Subcommand arguments"),
    config: str = typer.Option("config.toml", "--config", "-c", help="Path to config file"),
) -> None:
    """WordPress operations."""
    cfg = _load_config(config)
    wp = _build_wp(cfg)
    if wp is None:
        _print_json({"ok": False, "data": None, "error": "WordPress not configured"})
        raise typer.Exit(1)
    _, _, registry = _build_router(cfg)
    cli = TyperCLIAdapter(router=None, quota=None, registry=registry, wp=wp)
    result = cli.execute(["wp", subcommand, *args])
    _print_json(result)


@app.command()
def reset(
    provider: str = typer.Argument(..., help="Provider name to reset"),
    config: str = typer.Option("config.toml", "--config", "-c", help="Path to config file"),
) -> None:
    """Reset daily quota for a provider."""
    cfg = _load_config(config)
    _, quota, registry = _build_router(cfg)
    cli = TyperCLIAdapter(router=None, quota=quota, registry=registry)
    result = cli.execute(["reset", provider])
    _print_json(result)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Host to bind"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to bind"),
    config: str = typer.Option("config.toml", "--config", "-c", help="Path to config file"),
) -> None:
    """Run the OpenAI-compatible HTTP server."""
    import uvicorn

    cfg = _load_config(config)
    router, _, registry = _build_router(cfg)

    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    class ChatCompletionRequest(BaseModel):
        model: str
        messages: list[dict[str, Any]]
        max_tokens: int | None = None
        temperature: float | None = None
        top_p: float | None = None
        stream: bool = False

    fastapi_app = FastAPI(title="pc-free-router", version="0.1.0")

    @fastapi_app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request) -> Any:
        from .domain import ChatRequest, Message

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
            async def stream_gen():
                stream = router.execute_stream_with_failover(chat_req)
                async for chunk in stream:
                    yield f"data: {json.dumps({'id': chunk.request_id, 'object': 'chat.completion.chunk', 'model': chunk.model, 'choices': chunk.choices})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(stream_gen(), media_type="text/event-stream")

        result = await router.execute_with_failover(chat_req)
        return {
            "id": result.request_id,
            "object": "chat.completion",
            "model": result.model,
            "choices": result.choices,
            "usage": result.usage,
        }

    @fastapi_app.get("/health")
    async def health() -> dict[str, Any]:
        providers = registry.list_all()
        return {
            "status": "ok",
            "service": "pc_free_model_router_lite",
            "provider_count": len(providers),
        }

    @fastapi_app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        providers = registry.list_all()
        return {"object": "list", "data": [{"id": p.name, "object": "model", "owned_by": p.name} for p in providers]}

    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command()
def init_db(
    config: str = typer.Option("config.toml", "--config", "-c", help="Path to config file"),
) -> None:
    """Initialize the SQLite database."""
    cfg = _load_config(config)
    store = SQLiteQuotaStore(cfg.get_db_path())
    import asyncio

    asyncio.run(store._ensure_schema())
    _print_json({"ok": True, "data": {"message": "Database initialized"}, "error": None})


def main() -> None:
    app()


if __name__ == "__main__":
    main()