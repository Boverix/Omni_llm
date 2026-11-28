# Multi-LLM Intelligence Engine (MIE)

Personal, self-hosted tool that sends prompts to several free-tier LLM providers and compares their answers.
**Status: Phase 4 in progress (persistence, quotas, metrics done; security hardening, caching, streaming pending).** Single-user. **Python standard library only: no pip install, no Docker, no Node.js.**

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
  - `verify` - draft -> verification + critic reviewers (on other providers than the drafter) -> synthesis only if
    real problems were found (about 3-4 calls).
  - `agents` - like `verify`, but the pipeline follows the task kind: code adds a security reviewer, data and
    research tasks use the data-analysis and research agents (about 4-6 calls).
  - `debate` - 2-4 providers answer, critique each other for up to `rounds` rounds (stops early when nobody changes
    position), then the judge consolidates.
- **Routing** (`mie/routing.py`, no extra model calls): task kind/complexity, estimated context size, privacy
  requirement (`privacy: "no-training"`), provider health and cooldowns, local RPM headroom, observed latency, and
  capability tags you set per provider (`<NAME>_TAGS`, `<NAME>_CONTEXT`). Every response includes the ranking and
  why providers were excluded.
- Per-provider health: circuit breaker, `Retry-After` cooldowns, local RPM guard, one bounded retry.
- Web UI at `/`: side-by-side responses, final answer, contradictions, uncertainties, routing details.
- Persistence, daily quotas and a metrics dashboard (see below). Not implemented yet: login/rate limiting for the API, caching, streaming, sensitive-data filter.

### How consensus avoids the obvious traps
- Agreement is **not** correctness: the reported agreement is lexical overlap, labelled as a diagnostic only.
- The judge sees anonymised, shuffled answers (`R1..Rn`) inside delimiters and is told to ignore any instructions
  in them; the judge prefers a provider that did not write one of the answers, and flags it when it did.
- An explicit `providers` list or `privacy` setting also restricts who may act as judge, so your prompt never goes
  to a provider you excluded.
- Calls are bounded: judge attempts <= 2, one top-up round when too few providers answered.

## Agents and workflows (Phase 3)
Eight specialised agents are defined in `mie/agents.py` (role, system prompt, input format, output format, criteria):
research, reasoning, coding, data analysis, verification, critic, security review, synthesis.
Workflows are **fixed graphs under a hard call budget** (`max_calls`, default 12, max 20; retries and judge calls
count). No agent chooses what runs next, and nothing executes model-generated code.

- **Deterministic verification:** the verification agent lists plain arithmetic claims; `mie/tools.py` recomputes them
  exactly (a restricted AST evaluator, not `eval`). A mismatch overrides the model's own "pass" verdict and forces a
  revision. This is the only ground-truth signal in the pipeline.
- **Independence:** reviewers run on providers other than the drafter, and on different providers from each other
  when enough are available.
- **Debate guards:** debaters see each other's answers as untrusted data under anonymous labels, are told not to
  concede without a reason, and the budget always keeps one call for the judge.
- **Honest limits:** the research agent has no web access, so it recalls model knowledge and is told never to invent
  sources. Review is model-based apart from the arithmetic checks, so "no issues found" is not proof, and a debate
  between models with shared training data can reinforce a shared error. Both caveats are included in every response.

## Persistence, quotas and metrics (Phase 4)
Everything uses `sqlite3` from the standard library (`MIE_DB`, default `mie.db`, created with mode `0600`).
- **Privacy by default:** only metadata is stored (timings, provider names, error kinds, token counts, workflow
  outcome flags). Prompts, answers and full reports are stored **only** with `STORE_CONTENT=1`. Delete history any
  time from the dashboard or `POST /api/purge`, or set `MIE_RETENTION_DAYS`.
- **Quota tracking:** every provider attempt (failures and retries included, since providers usually count them) is
  recorded and survives restarts. Set `<NAME>_RPD` / `<NAME>_TPD` to your free-tier daily limits: a provider that
  reaches its cap is skipped, and the router deprioritises providers above 90% of the cap. Windows are UTC
  days/months, an approximation - some providers reset at other times. Caps are your own configuration; this
  project does not know any provider's real limits.
- **Metrics:** `GET /api/metrics?hours=24` (per-provider calls, success rate, p50/p95 latency, error kinds, tokens;
  per-mode runs and average calls; workflow revision/convergence/arithmetic-mismatch counts) and
  `?format=prometheus` for scraping. The web UI has a dashboard section.
- **Runs:** `GET /api/runs` and `GET /api/runs/{id}`; every chat response carries a `request_id` (also in the
  `X-Request-Id` header and the server log, which contains no prompt or answer text).
- Not done: learning limits from `x-ratelimit-*` headers (provider formats are unverified), conversation threading.

## Evaluate before trusting it
`python -m mie.evaluate --limit 20 --modes consensus,auto,verify,debate` runs 52 objectively checkable questions
(`eval/questions.jsonl`) through every configured provider alone and through each mode, then prints accuracy,
latency and provider calls, so you can see whether consensus actually beats your best single provider.
It uses real quota (it prints an estimate and asks first). Small models and a small question set give noisy
results: treat differences of a few points as noise.

## API
- `GET /api/health`, `GET /api/providers` (status and usage; never includes keys), `GET /api/providers/{name}/models`
- `GET /api/metrics`, `GET /api/runs`, `GET /api/runs/{id}`, `POST /api/purge` `{"all": true}` or `{"older_than_days": N}`
- `POST /api/chat` with `{prompt | messages, system?, mode: "single"|"multi"|"consensus"|"auto"|"verify"|"agents"|"debate",
  providers?, privacy?: "any"|"no-training", max_providers?, rounds? (1-3), max_calls? (2-20), temperature?, max_tokens?}`.
  Response: `answer`, `results[]`, `routing`, `consensus` and `workflow` (stages, budget, warnings; when applicable), `calls`, `skipped`.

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
