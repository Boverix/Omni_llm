# Multi-LLM Intelligence Engine (MIE)

Personal, self-hosted tool that sends prompts to several free-tier LLM providers and compares their answers.
**Status: Phase 1 (MVP).** Single-user. **Python standard library only: no pip install, no Docker, no Node.js.**

> **Disclaimer:** Public code, provided as-is. If you run it, you alone are responsible for your API keys,
> each provider's terms of service and quotas, and any data you send. Many free tiers may use prompts for
> training - do not send sensitive data.

## Run
Requires Python 3.11+.
```bash
cp .env.example .env              # add API keys + model ids
python -m mie                     # http://127.0.0.1:8000
python -m unittest discover -s tests -t .   # tests; no keys or network needed
```
Find valid model ids for your key: `GET /api/providers/<name>/models`. A provider is enabled only when both
`<NAME>_API_KEY` and `<NAME>_MODEL` are set.

## What works now
- OpenAI-compatible adapter with presets for Gemini, Groq, OpenRouter, Cloudflare Workers AI, SambaNova, Cerebras
  (add more in `mie/providers/registry.py`, or override any endpoint with `<NAME>_BASE_URL`).
- **Single** mode with automatic failover; **multi** mode with parallel fan-out and partial-failure tolerance.
- Per-provider health: circuit breaker, `Retry-After` cooldowns, optional local RPM guard, one bounded retry.
- Static web UI at `/` showing each model's response side by side.
- Not implemented yet: routing, consensus/contradiction detection, debate, agents (Phases 2-3).

## API
- `GET /api/health`, `GET /api/providers` (status; never includes keys), `GET /api/providers/{name}/models`
- `POST /api/chat` with `{prompt | messages, system?, mode: "single"|"multi", providers?, temperature?, max_tokens?}`

If `APP_TOKEN` is set, send `Authorization: Bearer <token>`.

## Security notes
- Keys live only in the server process; never sent to the browser, logs or error messages.
- Binds to localhost by default and refuses a non-local `HOST` without `APP_TOKEN`.
- Redirects from providers are refused so credentials cannot be forwarded elsewhere.
- Prompts and responses are never logged; only the request path, provider name and error kind.
- Do not pool several accounts to evade free-tier limits; that usually violates provider terms.

## Known limits of the stdlib design
No auto-generated OpenAPI docs, no HTTP connection reuse, and a request blocked in a provider call can't be
cancelled mid-flight (the per-call timeout bounds it). Persistence, when added, will use `sqlite3`.
