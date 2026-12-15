# pc_free_model_router_lite

PyCentric minimal-dependency white-room subsystem: quota-aware multi-LLM failover router with Site2CLI command registry.

## Features

- **Zero-dep runtime**: Python 3.12+ stdlib with only 3 dependencies (`aiosqlite`, `cryptography`, `typer`)
- **Quota-aware failover**: Automatic free-tier quota tracking across 140+ providers
- **Data sovereignty**: Hard blocks proprietary payloads from free routers (POPIA-grade)
- **Integer ZAR-cent cost tracking**: All monetary values stored as 64-bit integer cents
- **UTC midnight cooldowns**: Automatic daily quota reset at midnight UTC
- **OpenAI-compatible API**: Drop-in replacement for `/v1/chat/completions`
- **Sovereign embeddings**: `POST /v1/embeddings` with a deterministic, zero-dependency, CPU-first 384-dim local backend (`sovereign-embed-384`, alias `bge-small-en-v1.5`). Works offline with zero downloads; optional `fastembed` ONNX upgrade when installed and cached locally (`uv sync --extra fastembed`)
- **Site2CLI**: Convert any WordPress site into deterministic CLI interface
- **Afrihost Passenger ready**: WSGI entry point for cPanel hosting (R0-R99/mo)
- **Single binary**: PyInstaller `--onefile` (25-35 MB)

## Quick Start

### Installation

```bash
uv sync --all-extras --dev
```

### Configuration

Copy `config.toml` and customize:

```toml
encryption_passphrase = "your-secure-passphrase"
encryption_salt = "your-salt"
db_path = "data/router.db"

[[providers]]
name = "openrouter"
tier = "free"
data_tier = "oss"
capabilities = ["chat"]
base_url = "https://openrouter.ai/api"
api_key_env = "OPENROUTER_API_KEY"
max_tokens = 4096
cost_per_1k_tokens_cents = 0
daily_quota_tokens = 100000
```

### Initialize Database

```bash
uv run pc-free-router init-db
```

### CLI Usage

```bash
# Chat completion
uv run pc-free-router chat gpt-3.5-turbo "Hello, world!"

# Check quota
uv run pc-free-router quota

# List providers
uv run pc-free-router providers oss

# Scrape a website
uv run pc-free-router scrape "https://example.com" "h1"

# WordPress operations
uv run pc-free-router wp posts
uv run pc-free-router wp media image.png "Alt text"

# Reset quota
uv run pc-free-router reset openrouter
```

### HTTP Server

```bash
# Development
uv run pc-free-router serve --host 0.0.0.0 --port 8000

# Production (Afrihost Passenger)
# Deploy with passenger_wsgi.py
```

### Embeddings

`POST /v1/embeddings` accepts the OpenAI wire shape and runs fully offline by
default (no model downloads, no network):

```bash
curl http://127.0.0.1:8173/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["hello world", "sovereign embeddings"], "model": "sovereign-embed-384", "encoding_format": "float"}'
```

- Models: `sovereign-embed-384` (built-in default) and its alias `bge-small-en-v1.5`
- Output: 384-dimensional L2-normalized float vectors, standard OpenAI response shape
- `/health` and `/v1/models` advertise the `embeddings` capability
- Optional ONNX path: install `fastembed` (`uv sync --extra fastembed`) and pre-cache
  `BAAI/bge-small-en-v1.5`; the engine only uses it when the model is already on disk
  and otherwise falls back to the local hashing backend

### Environment Variables

```bash
export OPENROUTER_API_KEY="your-key"
export GROQ_API_KEY="your-key"
export PC_ROUTER_CONFIG="/path/to/config.toml"
```

## Architecture

```
+------------------+     +------------------+     +------------------+
|  DRIVER PORTS    |     |   CORE DOMAIN    |     |  DRIVEN PORTS    |
|------------------|     |------------------|     |------------------|
| CLICommandPort   |---->| RouterCore       |---->| QuotaStorePort   |
| HTTPRequestPort  |---->| FailoverEngine   |---->| ProviderPort     |
| ScrapeCommandPort|---->| QuotaTracker     |---->| BrowserPort      |
| ConfigPort       |---->| PIIGuard         |---->| WPApiPort        |
+------------------+     +------------------+     +------------------+
```

### Core Components

- **RouterCore**: Selects providers based on data tier and quota availability
- **FailoverEngine**: Executes requests with automatic retry and failover
- **QuotaTracker**: Manages daily token quotas with UTC midnight reset
- **PIIGuard**: Fernet encryption + SHA-256 blind index for PII protection
- **ProviderRegistry**: Manages provider registration and data-tier filtering

## Data Tier Enforcement

- `oss` providers: Only accept OSS-classified content
- `proprietary` providers: Accept proprietary content (encrypted at rest)
- Hard block: Proprietary data in OSS request raises `ValueError`

## Cost Tracking

All costs tracked in **integer ZAR cents** (64-bit):
- `cost_per_1k_tokens_cents` in provider config
- `cost_cents` in response usage
- Monthly ceiling: 781,000 ZAR cents (R7,810)

## Testing

```bash
# Run tests with coverage
uv run pytest --cov=src --cov-branch --cov-report=term-missing --cov-fail-under=90

# Lint
uv run ruff check .

# Audit (no em/en dashes)
uv run python3 -c "import pathlib; bad=[str(p) for p in pathlib.Path('.').rglob('*') if p.is_file() and p.suffix in ('.py','.md','.toml','.yml','.html','.json') and ('\u2014' in p.read_text(errors='ignore') or '\u2013' in p.read_text(errors='ignore'))]; assert not bad, bad; print('OK: 0 em/en-dashes')"
```

## Deployment

### Afrihost Passenger (cPanel)

1. Upload project to `~/pc_free_model_router_lite`
2. Set Python app in cPanel: `passenger_wsgi.py` as entry point
3. Configure environment variables in cPanel
4. Run `pc-free-router init-db` once via terminal

### Docker (optional)

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -e .
CMD ["pc-free-router", "serve", "--host", "0.0.0.0", "--port", "8000"]
```

### Single Binary (PyInstaller)

```bash
pip install pyinstaller
pyinstaller --onefile --name pc-free-router src/pc_free_model_router_lite/cli.py:main
```

## License

MIT License - Copyright (c) 2026 PyCentric (Pty) Ltd