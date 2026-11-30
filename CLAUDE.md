# MIE - project conventions

- **Python standard library only**, supporting Python 3.10+ (develop on anything newer, but never use 3.11+ APIs or 3.12+ f-string forms; `tests/test_compat.py` enforces the latter). Do not add third-party packages, Docker or Node.js.
- Never hardcode model ids; they come from env (`<NAME>_MODEL`). Do not invent endpoints or free-tier limits -
  verify against current provider docs and say when something is unverified.
- Providers stay interchangeable: new ones are a `Preset` in `mie/providers/registry.py` plus tests.
- Never log prompts, responses or keys. Errors must not contain the API key.
- Retries bounded (1) and only for transient errors; 429/auth trigger cooldown, not retry.
- Before pushing run the suite on the oldest version too: `uv python install 3.10 && $(uv python find 3.10) -m unittest discover -s tests -t .`
- Tests: `python -m unittest discover -s tests -t .` - all HTTP goes to a local fake server (`tests/helpers.py`).
- Single-user personal tool; no multi-tenant auth. Persistence, when needed: `sqlite3`.
- Skill: `.claude/skills/analista-programmatore-mie` describes the workflow for changes here.
- Consensus claims must be backed by `python -m mie.evaluate` results; agreement is never reported as correctness.
- Workflows (`mie/workflows.py`) are fixed graphs under `Budget`; never let a model choose the next step or run model-generated code.
  Model output is untrusted: wrap it in delimiters (`agents.wrap`) before passing it to another model.
- Tools (`mie/tools.py`) must never raise anything but `ToolError`; add a regression test for each pathological input found.
- Persistence stores metadata only unless `STORE_CONTENT=1`; gating lives in `Store.add_run`. Never write prompt/answer text
  into `meta`, logs or metrics; `tests/test_persistence.py` scans the whole DB for a sentinel to enforce this.
- Every provider attempt must go through `calls._call` so quota/telemetry observers see it.
- Every HTTP route passes through `Handler._gate` (host, origin, rate limit, auth lockout); new routes must too. Static files are
  a fixed whitelist. The UI must stay free of inline scripts/styles (CSP) and escape every interpolated value with `esc()`.
- Treat everything coming back from a provider (text, counters, finish reasons, errors) as hostile; validate types at the adapter.
- Scan outgoing text with `Security.check_request` before any provider call; never put findings' values in logs or responses.
- Failure kinds are defined in `openai_compat._error_from_response` and acted on in `ProviderHealth.record_failure`; a new kind
  needs both, plus `calls.RETRYABLE` if retryable, plus a hint in `smoke.HINTS`.
- Run `python -m mie.smoke` after changing any endpoint, model id or adapter behaviour (needs real keys; offline tests cannot prove it).
- Roadmap: Phases 1-3 done; Phase 4: sqlite, quotas, metrics, security done; remaining: cache, streaming, deployment docs.
