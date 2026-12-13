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
- Anything that parses text from a provider (`consensus._extract_json`, `agents.parse_agent_json`, the adapter) must be linear-time,
  bounded and raise only ordinary exceptions; `tests/test_hardening.py` holds the hostile-input regressions. Regexes over user
  text need a timing test (a JWT pattern was quadratic).
- A new setting must be added to `docs/CONFIGURATION.md` (`tests/test_docs.py` fails otherwise) and `.env.example`.
- Never let tests create `mie.db` in the repo: CLI tests set `MIE_DB=off` (see `tests/__init__.py`).
- `evalgen` level 1 is frozen (pinned by hash in `tests/test_evalgen.py`): change difficulty only through new levels.
- When a text replacement in a script "should have" applied, check it did (an unmatched `str.replace` is silent): twice a missing
  `--repeat` check and `--explain` branch went unnoticed until a test exercised the CLI path.
- A reviewer model can be wrong and overrule a right draft: any change to `verify`/`agents` is judged by `review fixed N, broke M` from
  `python -m mie.evaluate`, not by how plausible it sounds. Routing order for ties is `MIE_PREFER`, then alphabetical.
- Evaluation claims need the diagnostics (`judge decided N/M`) and the paired fixed/broke numbers, never accuracy alone.
- Rate-limit headers (`mie/ratelimit.py`) are hostile input like everything else from a provider: bounded, linear, never raising;
  a count of zero blocks a provider only until the stated reset and never longer than `MAX_LIMIT_BLOCK`.
- Routing adjustments from learned data (outcomes in `mie/learning.py`, reported headroom) are bounded and must stay far below
  `PREFER_BONUS`. Outcomes are relative (against the other providers), fade with age, and the judge's own answer is never rated by
  itself. Outage kinds (429, auth) are not outcomes of a task. `outcomes` holds names and numbers only (the sentinel scan covers it).
- Independent checks (`mie/verifiers.py`) never execute, import or evaluate model output (`ast.parse` only; arithmetic through `tools.safe_eval`)
  and never fetch anything. A verifier is linear-time, bounded, skips what is ambiguous instead of guessing, and reports `weak` for
  results that prove little (a parsing code block). `assurance` keeps agreement, correctness, evidence and consistency apart; with
  no applicable check the status is `unverified`, never `verified`.
- Web research (`mie/research.py`) is opt-in per request and fixed-step: the query is the user's own words, never model output, and
  no URL a model suggests is fetched. Page fetching goes through `check_url` (https, port 443, every resolved address public, connect
  to the checked address) and nothing else; page text is untrusted, delimited, and never executed. Keys travel in headers only.
  Summaries and run records keep counts, never queries, addresses or page text. Web answers are not cached.
- Tier instances are named `<name>:<tier>`; anything that derives an env-var name from a provider name must use `Provider.env_name`
  / `model_setting`, not `name.upper()`.
- Streaming (`mie/streaming.py`): `start`/`call`/`done` stay unchanged; tokens only with `stream_tokens`, only for prose roles, never the
  judge/reviewers. Cancelling must close connections (`CancelToken.on_cancel`); `cancelled` is a no-penalty kind and never cached.
- Conversation text (`mie/conversations.py`) lives in memory unless `STORE_CONTENT=1`; list routes return ids and sizes only.
- Not supported, open ideas: provider-native JSON mode
  (unverified per provider), more non-arithmetic evaluation categories.
