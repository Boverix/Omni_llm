# Configuration reference

MIE reads settings from environment variables. For development put them in a `.env` file next to where you start it
(`cp .env.example .env`; inline `# comments` are allowed); on a server use the file named by `MIE_ENV_FILE`. Real environment
variables always win over the file. **Never commit `.env`.**

## Providers

A provider is enabled only when its `<NAME>_MODEL` is set (and, for hosted providers, `<NAME>_API_KEY`).
`<NAME>` is one of `GEMINI`, `GROQ`, `OPENROUTER`, `SAMBANOVA`, `CEREBRAS`, `NVIDIA`, `CLOUDFLARE`, and the key-less local
servers `OLLAMA`, `LMSTUDIO`, `LLAMACPP`.

| Variable | Default | Meaning |
|---|---|---|
| `<NAME>_API_KEY` | none | The provider's key. Stays on the server; never sent to the browser. Not needed for local servers. |
| `<NAME>_MODEL` | none | Model id exactly as the provider lists it (`python -m mie.smoke --list <name>`). Vendor prefixes such as `openai/` are part of the id. |
| `<NAME>_BASE_URL` | built-in preset | Override the endpoint (OpenAI-compatible, ending in `/v1`). |
| `<NAME>_PRIVACY` | preset (`unknown`; local servers: `no-training`) | `no-training`, `may-train` or `unknown`. Requests with `privacy: "no-training"` only use `no-training` providers. A local preset pointed at another machine becomes `unknown` unless you declare it. |
| `<NAME>_TAGS` | none | Comma list that helps routing: `code`, `reasoning`, `research`, `data`, `fast`, `strong`, `judge`. |
| `<NAME>_CONTEXT` | unknown | Context window in tokens; providers that are too small for a prompt are skipped. |
| `<NAME>_RPM` | none | Local requests-per-minute guard. |
| `<NAME>_RPD` | none | Requests per UTC day; the provider is skipped once used up (counted across the server and the CLI tools). |
| `<NAME>_TPD` | none | Tokens per UTC day, same behaviour. |
| `<NAME>_TIMEOUT` | 45 s (local servers 180 s) | Seconds per call. |
| `<NAME>_MODEL_<TIER>` | none | Adds a second (third, ...) model behind the same account and key, as its own provider called `<name>:<tier>` (for example `GROQ_MODEL_STRONG=...` gives `groq:strong`). Each instance has its own counters, cooldowns and quota limits, and gets the tag `<tier>` (use `fast` or `strong` to feed routing). `<TIER>` is letters and digits. Use the instance name in `MIE_PREFER`, `providers` and `JUDGE_PROVIDER`. Instances of one provider share the provider's real account limits, which MIE cannot see unless the provider reports them in headers. |
| `<NAME>_<TIER>_RPM` | inherited | Per-tier override of the limits above: `<NAME>_<TIER>_RPM`, `<NAME>_<TIER>_RPD`, `<NAME>_<TIER>_TPD`, `<NAME>_<TIER>_CONTEXT`, `<NAME>_<TIER>_TAGS` and `<NAME>_<TIER>_TIMEOUT`. Without an override the tier uses the provider's own `<NAME>_...` value. |
| `CLOUDFLARE_ACCOUNT_ID` | none | Required for Cloudflare Workers AI. |
| `MIE_PREFER` | none | Comma list of provider names, best first (`groq,nvidia,gemini`). Automatic ordering (single mode, and which providers answer in consensus/debate/verify) follows it. It yields when a provider is unavailable or within 10% of its daily cap. Without it, ties break alphabetically. `python -m mie.evaluate` prints a suggested value from your own results. |
| `JUDGE_PROVIDER` | none | Preferred judge for `consensus`/`debate`. Set it to a fast provider when you also use a slow local model. |
| `MIE_SEARCH_URL` | none | Turns on web research for requests that send `"research": true`: the full address of your search endpoint (for example a SearXNG instance's `/search`). It is trusted, so it may be on localhost. The first 300 characters of the user's last message are sent to it as the query. Without it, `research: true` only reports `not configured`. The reply formats are the services' published JSON as the author knows it and have not been checked against the live services. |
| `MIE_SEARCH_STYLE` | `searxng` | `searxng` or `brave`: how to talk to the search endpoint and read its results. |
| `MIE_SEARCH_KEY` | none | Key for the search endpoint, sent in a header (`X-Subscription-Token` for `brave`, `Authorization: Bearer` otherwise), never in the address, a log or an error. |
| `MIE_CONVERSATION_TTL_HOURS` | 24 | How long an idle conversation thread (request field `conversation_id`) is kept in memory; 0 switches threads off. With `STORE_CONTENT=1` threads are also stored in the database and do not expire by this setting. |
| `MIE_CONVERSATION_MAX` | 100 | Most conversation threads kept at once; the least recently used goes first. |
| `MIE_RESEARCH_SOURCES` | 4 | How many pages to fetch per request (1-8, at most two from one site). Pages are fetched over https only from public addresses; see README. |
| `SUMMARY_PROVIDER` | none | Preferred provider for the history summary (`history_overflow: "summarize"`). Without it the best ranked provider that satisfies the request's privacy class writes the summary. A named provider that is unavailable falls back to trimming. |

## Routing and quota

| Variable | Default | Meaning |
|---|---|---|
| `MIE_AUTO_MIN_HEADROOM` | `0.2` | `auto` mode only uses consensus for a complex task while every provider that would take part has at least this fraction (0-1) of its quota left; otherwise the best single provider answers. Headroom is the tightest of: local RPM window, daily request cap, and the remaining quota the provider reports in its own response headers. Providers with no known limit never block. |
| `MIE_AUTO_CONSENSUS_SHARE` | off | Optional cap (0-1) on how many of the last 20 `auto` requests may use consensus, e.g. `0.3` keeps most traffic on one provider even when many tasks look complex. |
| `MIE_ADAPTIVE` | off | `1` lets routing use what MIE has learned. Outcomes are always recorded as numbers per provider and task kind (never any text): answered or ran out of tokens, ranked among the best by the consensus judge (relative, not the judge's absolute score), calculator-confirmed arithmetic (counted three times). A provider needs about 5 outcomes before it counts and about 20 for full effect; each is compared with the other providers, old outcomes lose half their weight every 14 days, and the total effect on ranking is at most 3 points. It also orders the drafter of `verify`/`agents` and the judge of `consensus`. `MIE_PREFER` still outranks it. A judge can be biased, so check your own results: `GET /api/metrics` lists the table under `skill`, and `python -m mie.evaluate` shows whether consensus is better at all. |
| `MIE_AUTO_TRUST` | 0.75 | With `MIE_ADAPTIVE=1`: `auto` answers a complex task with the best provider alone, without consensus, when that provider has won at least this share (0.5-1.0) of its comparisons on this kind of task over 10 or more recent outcomes. Outcomes fade, so consensus comes back by itself and refreshes the record. |

Real quota: whatever a provider reports in `x-ratelimit-*` / `ratelimit-*` headers (remaining requests and tokens, reset time) is used
automatically; nothing is configured and no provider's limits are assumed. A reported count of zero keeps that provider out until its
stated reset (at most 6 hours). `python -m mie.smoke` has a `limits` column showing whether each provider sends them.

## Server and security

| Variable | Default | Meaning |
|---|---|---|
| `HOST` | `127.0.0.1` | Listen address. A non-local value requires `APP_TOKEN` (16+ characters) and `MIE_ALLOWED_HOSTS`. |
| `PORT` | `8000` | Listen port. |
| `APP_TOKEN` | none | Bearer token for `/api/*`. Unset means open to anyone who can reach the port: acceptable only on localhost. |
| `MIE_ALLOWED_HOSTS` | local names | Comma list of host names clients use (`mie.example.com`); other `Host` headers are refused (DNS-rebinding defence). |
| `MIE_TRUST_PROXY` | off | `1` to believe `X-Forwarded-For`. Only behind your own reverse proxy that REPLACES the header. |
| `MIE_TRUSTED_PROXIES` | `1` | How many proxies sit in front (the client is that many entries from the right). |
| `MIE_RATE_LIMIT` | `120` | API requests per minute per client. |
| `MIE_CHAT_RATE_LIMIT` | `30` | Chat requests per minute per client. |
| `MIE_MAX_CONCURRENT` | `8` | Chat requests running at once (more get 503). |
| `MIE_MAX_CONNECTIONS` | `64` | Open connections (each holds a thread; more are refused with 503). |
| `SENSITIVE_FILTER` | `block` | `block`, `mask` or `off`: what to do with secrets and card numbers found in prompts. |
| `LOG_LEVEL` | `INFO` | Python logging level. Logs never contain prompts, answers, keys or query strings. |
| `MIE_ENV_FILE` | `.env` | Settings file to read. |

## Data

| Variable | Default | Meaning |
|---|---|---|
| `MIE_DB` | `mie.db` | SQLite file (mode 0600) for run history and usage counters. `off` keeps it in memory. The CLI tools use the same file so daily caps stay accurate. |
| `STORE_CONTENT` | off | `1` also stores prompts, answers and full reports. By default only metadata is stored. |
| `MIE_RETENTION_DAYS` | keep | Delete history older than this (checked at startup and every 6 hours). Keep it at 31 or more if you use monthly numbers. |
| `MIE_CACHE_TTL` | `0` (off) | Seconds to keep answers in memory so an identical repeat costs no quota. |
| `MIE_CACHE_ENTRIES` | `256` | Maximum cached answers. |
| `MIE_CACHE_ALL` | off | `1` also caches requests with temperature above 0 (by default only `temperature: 0` is cached). |
