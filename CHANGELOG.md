# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-10

### Added
- Initial GA release of pc_free_model_router_lite
- Quota-aware multi-LLM failover router with OSS/proprietary data tier enforcement
- SQLite-backed quota tracking with daily reset and cooldown logic
- Fernet-based PII guard with encryption, decryption, and blind indexing
- HTTP provider adapter with streaming chat completions support
- Playwright-based browser adapter with urllib fallback for scraping
- WordPress REST API adapter for posts and media upload
- FastAPI-compatible HTTP server with OpenAI-compatible endpoints
- Typer-based CLI with chat, quota, providers, scrape, wp, reset, serve, and init-db commands
- Configuration via TOML with provider definitions, encryption, and database settings

### Changed
- Refactored async generator methods to use `def` with `yield` for proper type compatibility
- Added URL scheme validation to prevent SSRF vulnerabilities (http/https only)
- Replaced assert statements with explicit runtime checks for production safety
- Added `db_path` property to `QuotaStorePort` and `store` property to `QuotaTrackerPort`
- Improved type annotations across all protocols and implementations

### Fixed
- Resolved all radon/xenon cyclomatic complexity violations (complexity <= B)
- Fixed all ty type errors including async generator return types and missing attributes
- Addressed all bandit security findings (urllib URL validation, assert removal)
- Ensured zero Unicode em-dashes/en-dashes in source code
- All modified files under 400 lines

### Security
- URL validation for all outbound HTTP requests to prevent SSRF
- Removed assert statements that could be optimized away in production
- Fernet encryption with PBKDF2 key derivation for PII protection