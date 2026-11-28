# Multi-LLM Intelligence Engine (MIE)

Personal, self-hosted platform that sends prompts to several free-tier LLM providers and compares their answers.
**Status: Phase 1 (MVP).** Single-user; no multi-tenant auth.

> **Disclaimer:** This is public code provided as-is. If you run it, you alone are responsible for
> your API keys, each provider's terms of service and quotas, and any data you send to them.
> Many free tiers may use your prompts for training - do not send sensitive data.

## What works now
- Provider adapters for any OpenAI-compatible API: Gemini, Groq, OpenRouter, Cloudflare Workers AI, SambaNova, Cerebras (add more in `backend/app/providers/registry.py`).
- **Mode A (single)** with automatic failover; **Mode B (multi)** with parallel fan-out and partial-failure tolerance.
- Per-provider health: circuit breaker, `Retry-After` cooldowns, local RPM guard, bounded retries.
- Minimal web UI at `/` showing each model's response side by side; REST API at `/docs`.
- Modes C-F, routing, consensus and agents are **not implemented yet** (Phases 2-3). No Next.js frontend yet; the current UI is a static page.

## Run
```bash
cp .env.example .env        # add keys + model ids
cd backend && pip install -e '.[dev]'
uvicorn app.main:app --env-file ../.env   # http://127.0.0.1:8000
pytest                      # tests mock all HTTP; no keys needed
```
Docker: `docker compose up --build`.

Find valid model ids for your key: `GET /api/providers/<name>/models`.

## API
- `GET /api/health`, `GET /api/providers` (status, no secrets), `GET /api/providers/{name}/models`
- `POST /api/chat` `{prompt|messages, system?, mode: "single"|"multi", providers?, temperature?, max_tokens?}`

If `APP_TOKEN` is set, send `Authorization: Bearer <token>`.

## Design notes
- No model ids are hardcoded: providers rename/retire models; you choose them via env.
- Retries only for transient errors (timeout/network/5xx), at most one; 429 and auth errors trigger cooldown instead.
- Prompts and responses are never logged; only provider name and error kind.
- Do not pool multiple accounts to evade free-tier limits; that usually violates provider terms.

## Roadmap
Phase 2 routing + consensus/contradiction detection (with an evaluation set to prove it beats a single model) ->
Phase 3 agents/debate -> Phase 4 persistence (Postgres), metrics, hardening.
