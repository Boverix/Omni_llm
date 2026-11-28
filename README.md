# Multi-LLM Intelligence Engine (MIE)

Personal, self-hosted tool that sends prompts to several free-tier LLM providers and compares their answers.
**Status: Phase 2 (routing + consensus).** Single-user. **Python standard library only: no pip install, no Docker, no Node.js.**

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
- **Modes** (`mode` in the request):
  - `single` - one provider, automatic failover down the ranking.
  - `multi` - several providers in parallel, answers shown side by side (up to `max_providers`).
  - `consensus` - fan-out to the best 3 providers (`max_providers`), then a **judge** compares the answers claim by
    claim: agreements, contradictions (with who said what), unsupported claims, scores, open uncertainties and a
    consolidated answer. Falls back to a clearly labelled heuristic when no judge works.
  - `auto` - the router decides: simple prompts use one provider, complex ones escalate to `consensus`.
- **Routing** (`mie/routing.py`, no extra model calls): task kind/complexity, estimated context size, privacy
  requirement (`privacy: "no-training"`), provider health and cooldowns, local RPM headroom, observed latency, and
  capability tags you set per provider (`<NAME>_TAGS`, `<NAME>_CONTEXT`). Every response includes the ranking and
  why providers were excluded.
- Per-provider health: circuit breaker, `Retry-After` cooldowns, local RPM guard, one bounded retry.
- Web UI at `/`: side-by-side responses, final answer, contradictions, uncertainties, routing details.
- Not implemented yet: debate and specialised agents (Phase 3), persistence/metrics (Phase 4).

### How consensus avoids the obvious traps
- Agreement is **not** correctness: the reported agreement is lexical overlap, labelled as a diagnostic only.
- The judge sees anonymised, shuffled answers (`R1..Rn`) inside delimiters and is told to ignore any instructions
  in them; the judge prefers a provider that did not write one of the answers, and flags it when it did.
- An explicit `providers` list or `privacy` setting also restricts who may act as judge, so your prompt never goes
  to a provider you excluded.
- Calls are bounded: judge attempts <= 2, one top-up round when too few providers answered.

## Evaluate before trusting it
`python -m mie.evaluate --limit 20 --modes consensus,auto` runs 52 objectively checkable questions
(`eval/questions.jsonl`) through every configured provider alone and through each mode, then prints accuracy,
latency and provider calls, so you can see whether consensus actually beats your best single provider.
It uses real quota (it prints an estimate and asks first). Small models and a small question set give noisy
results: treat differences of a few points as noise.

## API
- `GET /api/health`, `GET /api/providers` (status; never includes keys), `GET /api/providers/{name}/models`
- `POST /api/chat` with `{prompt | messages, system?, mode: "single"|"multi"|"consensus"|"auto", providers?,
  privacy?: "any"|"no-training", max_providers?, temperature?, max_tokens?}`.
  Response: `answer`, `results[]`, `routing`, `consensus` (when applicable), `calls`, `skipped`.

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
