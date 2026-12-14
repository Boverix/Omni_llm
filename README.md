# Multi-LLM Intelligence Engine (MIE)

Personal, self-hosted tool that sends prompts to several free-tier LLM providers and compares their answers.
Whether the multi-model modes beat a single provider is measured, not assumed: see "Evaluate before trusting it". Single-user. **Python standard library only: no pip install, no Docker, no Node.js.**

> **Disclaimer:** Public code, provided as-is. If you run it, you alone are responsible for your API keys,
> each provider's terms of service and quotas, and any data you send. Many free tiers may use prompts for
> training - do not send sensitive data.

## Run
Requires Python 3.10 or newer (the test suite runs on 3.10, 3.11, 3.12 and 3.13).
```bash
cp .env.example .env              # add API keys + model ids
python -m mie                     # http://127.0.0.1:8000
python -m unittest discover -s tests -t .   # tests; no keys or network needed
```
Find valid model ids for your key: `GET /api/providers/<name>/models`. A provider is enabled only when both
`<NAME>_API_KEY` and `<NAME>_MODEL` are set.

## Features
- OpenAI-compatible adapter with presets for Gemini, Groq, OpenRouter, Cloudflare Workers AI, SambaNova, Cerebras, NVIDIA NIM
  (add more in `mie/providers/registry.py`, or override any endpoint with `<NAME>_BASE_URL`).
- **Modes** (`mode` in the request):
  - `single` - one provider, automatic failover down the ranking.
  - `multi` - several providers in parallel, answers shown side by side (up to `max_providers`).
  - `consensus` - fan-out to the best 3 providers (`max_providers`), then a **judge** compares the answers claim by
    claim: agreements, contradictions (with who said what), unsupported claims, scores, open uncertainties and a
    consolidated answer. Falls back to a clearly labelled heuristic when no judge works.
  - `auto` - the router decides: simple prompts use one provider; complex ones use `consensus` while the providers involved have
    quota headroom, otherwise the best single provider answers. The routing output says which and why.
  - `verify` - draft -> verification + critic reviewers (on other providers than the drafter) -> synthesis only if
    real problems were found (about 3-4 calls).
  - `agents` - like `verify`, but the pipeline follows the task kind: code adds a security reviewer, data and
    research tasks use the data-analysis and research agents (about 4-6 calls).
  - `debate` - 2-4 providers answer, critique each other for up to `rounds` rounds (stops early when nobody changes
    position), then the judge consolidates.
- **Routing** (`mie/routing.py`, no extra model calls; `MIE_PREFER=groq,nvidia,gemini` puts providers you trust first, otherwise ties go alphabetical): task kind,
  a transparent complexity score (the signals that fired are listed in the output), estimated context size, privacy
  requirement (`privacy: "no-training"`), provider health and cooldowns, local and reported quota headroom, observed latency, and
  capability tags you set per provider (`<NAME>_TAGS`, `<NAME>_CONTEXT`). Every response includes the ranking and
  why providers were excluded.
- **Quota learned from the provider**: whatever a provider reports in `x-ratelimit-*` / `ratelimit-*` headers (remaining requests and
  tokens, reset time) feeds routing and keeps an exhausted provider out until its reset (at most 6 hours); `python -m mie.smoke` shows
  which providers send them. `auto` mode's consensus threshold is `MIE_AUTO_MIN_HEADROOM`, with an optional cap on how often it
  is used (`MIE_AUTO_CONSENSUS_SHARE`).
- **Several models per account**: `GROQ_MODEL_STRONG=...` adds the provider `groq:strong` with its own counters, cooldowns, quota
  limits and routing tag; use that name in `MIE_PREFER`, `providers` and `JUDGE_PROVIDER`.
- **Learning from outcomes (opt-in, `MIE_ADAPTIVE=1`)**: every request records, per provider and task kind, whether it answered
  or ran out of tokens, whether the consensus judge ranked its answer among the best, and whether the calculator confirmed its
  arithmetic (numbers only, never text). Old outcomes fade (half-life 14 days) and each provider is compared with the others.
  The record moves routing by at most 3 points, orders the drafter of `verify`/`agents` and the judge of `consensus`, and lets
  `auto` skip consensus when the best provider wins at least 75% of its comparisons on that kind of task (`MIE_AUTO_TRUST`).
  `MIE_PREFER` still wins, and `routing` explains every adjustment. Outcomes are recorded even while the switch is off.
  `python -m mie.learn` shows what has been learned and `python -m mie.learn --reset` forgets it.
- **Agreement is not correctness.** Every answer comes with an `assurance` block of separate measurements that are never merged
  into one score: `correctness` (only what independent, deterministic checks confirmed or refuted: arithmetic written in the
  answer, weekday and day-count claims, JSON validity and a `json_schema` you supply, Python syntax of code blocks, which is
  parsed and never run), `agreement` (word overlap between the answers), `evidence` and `consistency` (what the consensus
  judge found). With no check applicable the status is `unverified`, however many models agree. `python -m mie.evaluate`
  reports how often answers were right by how much the models agreed. Not checked: running code or tests, citations and URLs,
  databases and files.
- Per-provider health: circuit breaker, `Retry-After` cooldowns, local RPM guard, one bounded retry.
- **Local models** (Ollama, LM Studio, llama.cpp): set `<NAME>_MODEL`, no key needed. They count as `no-training`
  providers, so `privacy: "no-training"` requests can use them; slower models get a 180 s default timeout.
  If you point one at another machine (`<NAME>_BASE_URL=http://192.168.1.150:8080/v1`) it is no longer assumed private:
  its privacy class becomes `unknown` until you declare `<NAME>_PRIVACY=no-training`, because the project cannot know
  who controls that host.
- Web UI at `/`: side-by-side responses, final answer, contradictions, uncertainties, routing details.
- Answer cache, live progress, persistence, daily quotas and a metrics dashboard (see below).
  Token-by-token streaming is available on `/api/chat/stream` (see below).

### How consensus avoids the obvious traps
- Agreement is **not** correctness: the reported agreement is lexical overlap, labelled as a diagnostic only.
- The judge sees anonymised, shuffled answers (`R1..Rn`) inside delimiters and is told to ignore any instructions
  in them; the judge prefers a provider that did not write one of the answers, and flags it when it did.
- An explicit `providers` list or `privacy` setting also restricts who may act as judge, so your prompt never goes
  to a provider you excluded.
- Calls are bounded: judge attempts <= 2, one top-up round when too few providers answered.

## Agents and workflows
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
- **Web research (opt-in):** a request with `"research": true` and `MIE_SEARCH_URL` set searches the web (your search
  endpoint, `searxng` or `brave` style), fetches up to `MIE_RESEARCH_SOURCES` pages, and gives the models their text as
  quotations to cite as `[S1]`; statements from memory must be marked `[memory]`. The reply's `research` block lists every
  source with its address, title, publication date and where that date came from, retrieval time and a content hash, and maps
  each sentence of the answer to `web` (cites a source, with a word-and-figure check against the page text), `memory` or
  `uncited`, so web-derived claims stay distinguishable from recollection. Dates are as the pages state them. The user's
  last message (first 300 characters) goes to your search endpoint, so leave it off for anything private. Pages are fetched
  over https only, from public addresses only (every resolved address is checked and the checked one is used), with at most
  three redirects, no compression, size and time limits and text content types only; page text is treated as untrusted
  data. Not done: following links the model suggests, PDFs, paywalled or script-rendered pages, and checking that a page
  really says what a sentence claims (the support check is lexical). Without research, the research agent only recalls what
  the models know and is told never to invent sources.
- **Honest limits:** review is model-based apart from the deterministic checks, so "no issues found" is not proof, and a debate
  between models with shared training data can reinforce a shared error. Both caveats are included in every response.

## Checking that your providers really work
Endpoints, model ids and response formats change, and none of them is verified by this project. After editing `.env`
(and whenever something breaks) run:

    python -m mie.smoke [--providers groq,gemini] [--no-models]

It makes at most 2 small requests per provider (a model-list call and one tiny completion), confirms the configured
model exists (and tells you the exact listed id when a vendor prefix such as `openai/` is missing), checks that token usage is reported (quota tracking needs it) and, on failure, prints the error kind
with a concrete fix (wrong key, wrong base URL or model id, rate limit, unreachable server ...). Exit code 0 means every
provider answered. `python -m mie.smoke --list <provider> [--filter free]` prints the exact model ids a provider offers
(on OpenRouter, free models usually end in `:free`); `--timeout N` overrides each provider's own timeout. `MIE_LIVE_SMOKE=1 python -m unittest tests.test_resilience.LiveSmokeTests` runs the same check as
an opt-in test; the normal suite never touches the network.

### Slow or reasoning local models
A small model on a CPU can be very slow (a few tokens per second), and models that "think" first (Qwen3 and similar) can
spend a whole token budget on hidden reasoning and return no text. MIE reports that as `truncated` (a request-sizing
problem, no penalty for the provider) and `python -m mie.smoke` shows it as working with a warning. Practical rules:
- use such a provider for `single`/`multi`, not as the **judge** in `consensus`/`debate` (the judge prompt contains every
  answer and can be thousands of tokens): set `JUDGE_PROVIDER=gemini` (or another fast provider);
- give it room: it needs a generous `max_tokens`, or turn its thinking off (Qwen3 documents a `/no_think` switch; your server
  may also have a reasoning option - check its `--help`);
- raise `<NAME>_TIMEOUT`, and check `python -m mie.smoke` for the measured latency before trusting multi-step modes;
- `python -m mie.evaluate` sends `max_tokens=512`, which a thinking model can exhaust: expect unanswered questions for it.

## Failure handling
Errors are classified so each gets the right response: `auth` (401), `permission` (403), `billing` (402) and `rate_limit`
(429) put the provider on cooldown (1 h, 30 min, 6 h, and the `Retry-After` value respectively); `bad_request`,
`too_large`, `context_exceeded` and `truncated` (no answer text before `max_tokens` ran out) are blamed on the request, not the provider, so the provider stays available and
the request fails over to the next one; `timeout`, `network`, `server` and `overloaded` count towards the circuit
breaker and are retried once with exponential backoff plus jitter. `Retry-After` is read as seconds or an HTTP date and
can only lengthen a wait; if it asks for more than 10 s the request fails over instead of blocking.

## Documentation
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): install, systemd, TLS reverse proxy (nginx/Caddy examples in `deploy/`), backups, upgrades, troubleshooting, checklist.
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md): every setting. A test fails if the code reads a setting that is not documented there.

## Answer cache and live progress
- **Cache** (`MIE_CACHE_TTL=300` turns it on): an identical request with `temperature: 0` is answered from memory at no quota
  cost, and identical requests arriving together share one run. Failures are never cached, the cache lives in memory only and
  "delete everything" clears it. Responses carry `"cache": "hit" | "dedup" | "miss"`. In the web page tick *reproducible* to send
  temperature 0.
- **Live progress** (`POST /api/chat/stream`, the *live progress* tick in the page): server-sent events `start`, one `call` per
  provider attempt (provider, outcome, milliseconds, never answer text), then `done` with the same body as `/api/chat`. These
  three are unchanged; a client that knows only them keeps working. Further events: `status` (provider, role, `started` |
  `streaming` | `restarted` | `cancelled`), `stage` (an intermediate result of `verify`/`agents`/`debate`: agent, provider, ok,
  round, output cut to 2000 characters) and `synthesis` (the final answer as soon as the mode has it). With `"stream_tokens": true`
  the providers are called in streaming mode and `token` events (provider, role, text) carry the answer as it is written; only
  prose roles stream (answers, research, reasoning, coding, data analysis), never the JSON-producing judge or reviewers. Streamed
  replies may lack token counts. Streaming against real providers is unverified: run `python -m mie.smoke`.
- **In the web page**: *live progress* + *stream text* show each provider's text as it is written, *Stop* cancels the run, and
  *conversation* keeps a thread (*New conversation* starts another).
  The page follows the Web Interface Guidelines checklist (labels, skip link, live status region, visible focus, Ctrl/⌘+Enter to send).
  *Up to N tokens* and *retry when cut off* set `max_tokens` and `grow_on_truncation` (defaults 4096 and on; the API default stays 1024).
- **Cancellation**: closing the connection, or `POST /api/chat/cancel {"request_id": "..."}` (the id is in the `start` event),
  stops new provider attempts and closes the ones in flight. A cancelled run is not cached and does not count against a provider.
- **Conversations**: `{"prompt": "...", "conversation_id": "new" | "<id>"}` keeps the history on the server (the response has
  `conversation: {id, turns}`); each id is isolated, one request at a time per id (409 otherwise), and `messages` cannot be combined
  with an id. Without an id nothing changes. History is memory-only (`MIE_CONVERSATION_TTL_HOURS`, `MIE_CONVERSATION_MAX`) unless
  `STORE_CONTENT=1`. Routes: `GET /api/conversations` (ids and sizes, no text), `GET /api/conversations/<id>`,
  `POST /api/conversations/delete {"id"}`; "delete history" clears them too. Conversation requests bypass the cache.

## Persistence, quotas and metrics
Everything uses `sqlite3` from the standard library (`MIE_DB`, default `mie.db`, created with mode `0600`).
- **Privacy by default:** only metadata is stored (timings, provider names, error kinds, token counts, workflow
  outcome flags). Prompts, answers and full reports are stored **only** with `STORE_CONTENT=1`. Delete history any
  time from the dashboard or `POST /api/purge`, or set `MIE_RETENTION_DAYS`.
- **Quota tracking:** every provider attempt (failures and retries included, since providers usually count them) is
  recorded and survives restarts. Set `<NAME>_RPD` / `<NAME>_TPD` to your free-tier daily limits: a provider that
  reaches its cap is skipped, and the router deprioritises providers above 90% of the cap. Windows are UTC
  days/months, an approximation - some providers reset at other times. Caps are your own configuration; this
  project does not know any provider's real limits. When a provider reports its own remaining quota in response headers, that
  is used as well (see above).
- **Metrics:** `GET /api/metrics?hours=24` (per-provider calls, success rate, p50/p95 latency, error kinds, tokens;
  per-mode runs and average calls; workflow revision/convergence/arithmetic-mismatch counts; `skill`: the judge's average
  score per provider and task kind) and
  `?format=prometheus` for scraping. The web UI has a dashboard section.
- **Runs:** `GET /api/runs` and `GET /api/runs/{id}`; every chat response carries a `request_id` (also in the
  `X-Request-Id` header and the server log, which contains no prompt or answer text).
- Not supported: conversation threading.

## Evaluate before trusting it
`python -m mie.evaluate --providers gemini,groq,nvidia --hard-only --hard 32 --hard-level 2 --modes consensus,verify --max-tokens 4096 --delay 3` runs objectively checkable questions
(the hand-written set in `eval/questions.jsonl` and/or generated ones) through every configured provider alone and through each mode, then prints accuracy,
latency and provider calls, so you can see whether consensus actually beats your best single provider.
**Pick questions that can discriminate.** The hand-written questions are easy: strong models all score 100%, so
nothing can be compared. `--hard N` adds generated questions with machine-computed answers
that single models do get wrong (5-digit multiplication, modular arithmetic, weekdays, day counts, letter counting, string
reversal, gcd, prime factors, base conversion ...); `--hard-only` skips the easy set; `--seed` makes a run reproducible;
`--sample N` and `--categories` pick from the file set; `--repeat N` runs everything N times. The generated set has 16 task types, three of
them not arithmetic (code tracing, constraint puzzles, word tasks), so `verify`'s calculator gives it no advantage there. The report counts, question by question, how many a mode **fixed**
and **broke** compared with the best single provider, which is the number to trust at small sample sizes. Use at least
about 30 questions before believing a difference.

**Run out of tokens is not the same as wrong.** Reasoning models spend their reply budget thinking; if it runs out they return
nothing, which would be scored as a wrong answer and make the table measure thinking room instead of accuracy. The evaluator therefore retries such a call once with double the tokens (`--no-grow`
turns that off), counts the retry in calls and tokens, and the report shows, for every row, how many questions went unanswered
and why, plus accuracy *when answered*. The same retry is available to API users as `"grow_on_truncation": true`.

**Does review help or hurt?** For `verify`/`agents` each row records whether the *draft* was right before review. The report then
says how many right drafts review overruled and how many wrong ones it repaired, split by evidence: the arithmetic checker
(ground truth) versus reviewer opinion only. It warns when review made answers worse. `revise_when` (request field) and the
modes `verify:agreement` and `verify:tool` restrict when a draft may be overruled: `agreement` needs the checker or two
different reviewers to agree, `tool` only the checker. Concerns are still reported, just not acted on. Compare them in one run:
`--modes verify,verify:agreement,verify:tool`.

In the web page the *Review may overrule* selector sets this per request, and the workflow panel says when concerns were raised but the answer was left unchanged.

**Independent judge.** `--max-providers 2` makes consensus/debate use two answerers, leaving a third provider free to judge a
debate it did not take part in (the report shows `judge also wrote an answer in N`; with all providers answering, that is every time).

**Which provider should I prefer?** The report ends with a suggested `MIE_PREFER=...` and `JUDGE_PROVIDER=...` from the single-provider
results, and says when the top two are within each other's confidence interval.

**Keep answers, re-score later.** `--save-answers` stores each full answer and its answer key; after fixing a too-strict pattern in
`eval/questions.jsonl`, `python -m mie.evaluate --regrade eval-report.json` re-scores the saved run with no provider calls.
`--modes consensus:synth` compares the judge rewriting the answers (mixture-of-agents style) against the default of choosing among them.
When one provider clearly leads a question category, the report suggests `<NAME>_TAGS` hints for routing.

**Difficulty.** `--hard-level 2|3` uses longer numbers, strings and lists (level 1 is frozen: its questions are byte-identical
across versions so saved results stay comparable). Use it when the best provider already scores about 90%: a mode cannot show it
helps if there is almost nothing left to fix.

**Why did a mode win or lose?** `python -m mie.evaluate --explain eval-report.json [--only verify]` works offline on a saved
report and lists, question by question, what a mode fixed or broke compared with the best single provider: the question, the
gold answer, both answers, and whether the draft was revised or the judge fell back. Look at the broken ones before drawing
conclusions from the accuracy numbers.

It uses real quota (it prints an estimate and asks first). Before the run it sends one tiny request to each provider and
skips the ones that would waste it (bad key, no credits, wrong model id, or slower than 25 s); `--providers` picks a subset,
`--no-preflight` skips the check, and `--max-tokens` raises the reply budget for reasoning models. The report shows 95% confidence intervals, a sign-test p-value
for each mode against the best single provider, tokens per question, and what happened *inside* each mode: how often the judge
really judged versus fell back to "most similar answer", how many drafts went unreviewed, how many calls ran out of tokens. If
the judge keeps falling back, the "consensus" number is measuring something else, and the report says so. Small models and a small question set give noisy
results: treat differences of a few points as noise.

## API
- `GET /api/health`, `GET /api/providers` (status and usage; never includes keys), `GET /api/providers/{name}/models`
- `GET /api/metrics`, `GET /api/runs`, `GET /api/runs/{id}`, `POST /api/purge` `{"all": true}` or `{"older_than_days": N}`
- `POST /api/chat/stream`: same body, answered as server-sent events (see above)
- `POST /api/chat` with `{prompt | messages, system?, mode: "single"|"multi"|"consensus"|"auto"|"verify"|"agents"|"debate",
  providers?, privacy?: "any"|"no-training", max_providers?, rounds? (1-3), max_calls? (2-20), temperature?, max_tokens?}`.
  `grow_on_truncation: true` retries once with double the tokens when a model runs out before answering. `revise_when: "any"|"agreement"|"tool"` controls when verify/agents may overrule a draft. `judge_style: "select"|"synthesize"` makes the consensus/debate judge choose among the answers or rework them. `research: true` adds web sources (see Web research). `json_schema` (an object, a documented subset of JSON Schema: type, required, properties, additionalProperties, items, enum, const, minimum, maximum, minLength, maxLength, minItems, maxItems) makes the answer's JSON part of the `assurance` checks. `max_history_tokens` (256-200000) keeps a long `messages` history within an estimated token budget: the oldest turns go first, system messages and the last message always stay, and `history_overflow: "trim"` (default) drops them while `"summarize"` replaces them with a short summary written by one extra provider call (counted in `calls` and `tokens`; if it fails the history is trimmed). What happened is reported in `routing.history`. Provider names are the configured ones, including tier instances such as `groq:strong`.
  Response: `answer`, `results[]`, `routing`, `consensus` and `workflow` (stages, budget, warnings; when applicable), `calls`, `skipped`.

If `APP_TOKEN` is set, send `Authorization: Bearer <token>`.

## Security
Threat model: a personal tool that holds your provider keys and spends your free quotas. The main risks are other
people or web pages reaching the port, secrets typed into prompts, and hostile text coming back from models.

- **Network exposure:** binds to `127.0.0.1` by default. A non-local `HOST` is refused unless `APP_TOKEN` (at least
  16 characters) and `MIE_ALLOWED_HOSTS` are set. Run it behind your own TLS reverse proxy if you expose it; the server
  itself speaks plain HTTP.
- **Bearer token:** `APP_TOKEN`, compared in constant time. After 5 bad attempts within 5 minutes a client is locked
  out for 5 minutes, even with the right token.
- **Browser attacks:** requests whose `Host` is not on the allowlist are refused (DNS rebinding), and state-changing
  requests carrying a foreign `Origin` are refused (a malicious web page cannot POST to your localhost server). No CORS
  headers are sent. The UI is served with a strict CSP (`default-src 'none'`, scripts and styles only from the
  server itself, no inline code), `X-Frame-Options: DENY` and `nosniff`.
- **Connections and proxies:** at most `MIE_MAX_CONNECTIONS` open connections (each holds a thread), a 10 s limit to send a request
  line and headers, and `X-Forwarded-For` is only believed with `MIE_TRUST_PROXY=1`, counted from the right
  (`MIE_TRUSTED_PROXIES`) so a client-written first entry cannot dodge the rate limit or lockout.
- **Rate limits:** per client address, `MIE_RATE_LIMIT` (all API) and `MIE_CHAT_RATE_LIMIT` (chat), with a small burst so
  a leaked token cannot drain your quotas quickly; `MIE_MAX_CONCURRENT` caps simultaneous chats (503 when full).
- **Sensitive-data filter:** before anything is sent to a provider, every prompt, system prompt and history message is
  scanned for API keys (including the ones configured in your `.env`), private keys, JWTs, `password = ...`
  assignments and Luhn-valid card numbers. `SENSITIVE_FILTER=block` (default) rejects the request with the kinds and
  locations found (never the values); `mask` replaces them with `[REDACTED:kind]`; `off` disables it; a single request
  can opt out with `"allow_sensitive": true`. It is a safety net with pattern limits, not a guarantee: it will not catch
  personal data like names or addresses.
- **Keys and logs:** keys exist only in the server process, never in responses, errors, `repr` or logs. Logs hold the
  request path, provider names, error kinds and request ids, never prompts, answers, query strings or findings.
  Startup warns when `.env` is readable by other users or no token is set.
- **Untrusted model output:** provider counters are coerced to integers, model text is HTML-escaped in the UI, and
  model answers are wrapped as data before being shown to other models. Redirects from providers are refused.
- **Robustness:** 1 MB body cap, idle-socket timeout, restricted file serving (a fixed allowlist, so no path
  traversal), generic 500 errors, hostile JSON handled without crashing. `tests/test_security.py` attacks a live
  server with all of these.
- **Review:** all SQL uses constant statements with bound parameters, and every interpolated value in the UI goes through `esc()`.
  Pattern scanners (`security-pen-testing`, `senior-security`) are useful for review but are not a penetration test.
- Do not pool several accounts to evade free-tier limits; that usually violates provider terms.

## Known limits of the stdlib design
No auto-generated OpenAPI docs, no HTTP connection reuse, and a request blocked in a provider call can't be
cancelled mid-flight (the per-call timeout bounds it). Persistence uses `sqlite3`.
