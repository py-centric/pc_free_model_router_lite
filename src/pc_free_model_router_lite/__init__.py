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
from .failover_engine import FailoverEngine
from .fastapi_adapter import FastAPIAdapter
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
    "ScrapeJob",
    "ScrapeResult",
    "SQLiteQuotaStore",
    "TyperCLIAdapter",
    "WPApiPort",
    "WPRESTAdapter",
    "app",
    "main",
    "make_json_output",
]