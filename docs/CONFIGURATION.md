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
| `CLOUDFLARE_ACCOUNT_ID` | none | Required for Cloudflare Workers AI. |
| `MIE_PREFER` | none | Comma list of provider names, best first (`groq,nvidia,gemini`). Automatic ordering (single mode, and which providers answer in consensus/debate/verify) follows it. It yields when a provider is unavailable or within 10% of its daily cap. Without it, ties break alphabetically. `python -m mie.evaluate` prints a suggested value from your own results. |
| `JUDGE_PROVIDER` | none | Preferred judge for `consensus`/`debate`. Set it to a fast provider when you also use a slow local model. |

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
