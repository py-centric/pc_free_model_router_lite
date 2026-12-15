from __future__ import annotations

from .browser_adapter import PlaywrightBrowserAdapter
from .cli import app, main
from .cli_adapter import TyperCLIAdapter
from .config_adapter import ConfigTOMLAdapter
from .domain import (
    BrowserPort,
    ChatChunk,
    ChatRequest,
    ChatResponse,
    ConfigPort,
    DataTier,
    EmbeddingRequest,
    EmbeddingResponse,
    JSONOutput,
    Message,
    ModelCapability,
    Provider,
    ProviderPort,
    ProviderTier,
    QuotaSnapshot,
    QuotaStorePort,
    ScrapeJob,
    ScrapeResult,
    WPApiPort,
    make_json_output,
)
from .embedding_engine import SovereignEmbeddingEngine
from .failover_engine import FailoverEngine
from .fastapi_adapter import FastAPIAdapter, create_app
from .http_provider import HTTPProviderAdapter
from .pii_guard import FernetPIIGuard
from .quota_store import SQLiteQuotaStore
from .quota_tracker import QuotaTracker
from .registry import ProviderRegistry
from .router_core import RouterCore
from .wp_adapter import WPRESTAdapter

__version__ = "1.0.0"

__all__ = [
    "BrowserPort",
    "ChatChunk",
    "ChatRequest",
    "ChatResponse",
    "ConfigPort",
    "ConfigTOMLAdapter",
    "DataTier",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "FailoverEngine",
    "FastAPIAdapter",
    "FernetPIIGuard",
    "HTTPProviderAdapter",
    "JSONOutput",
    "Message",
    "ModelCapability",
    "PlaywrightBrowserAdapter",
    "Provider",
    "ProviderPort",
    "ProviderRegistry",
    "ProviderTier",
    "QuotaSnapshot",
    "QuotaStorePort",
    "QuotaTracker",
    "RouterCore",
    "SQLiteQuotaStore",
    "ScrapeJob",
    "ScrapeResult",
    "SovereignEmbeddingEngine",
    "TyperCLIAdapter",
    "WPApiPort",
    "WPRESTAdapter",
    "app",
    "create_app",
    "main",
    "make_json_output",
]