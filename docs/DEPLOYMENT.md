# Deployment guide

MIE is a personal, single-user tool. This guide covers running it on your own computer or a small Linux server. It is **not**
a multi-user service and speaks plain HTTP: if you expose it beyond your own machine, put a TLS reverse proxy in front.
All variables are described in [CONFIGURATION.md](CONFIGURATION.md).

> **What was and was not tested.** The application is covered by automated tests on Python 3.10-3.13 and was exercised in a real
> browser. The systemd unit and the nginx/Caddy examples below use standard directives but could **not** be run in the
> environment this project was written in. Verify them with the commands shown before relying on them.

## 1. Pick how you will use it

| You want | Run it like this |
|---|---|
| Only on this computer | `python -m mie` with the defaults (`127.0.0.1`). Nothing else to configure. |
| From other devices on your home network | Set `HOST`, a long `APP_TOKEN`, and `MIE_ALLOWED_HOSTS` (see 2). Traffic is unencrypted on the LAN; acceptable only on a network you trust. |
| From anywhere | Keep MIE on `127.0.0.1` and put nginx or Caddy with TLS in front (see 4), or use an SSH tunnel: `ssh -L 8000:127.0.0.1:8000 you@server`. |

## 2. Install

Requires Python 3.10 or newer and nothing else (no pip packages, Docker or Node.js).

```bash
sudo useradd --system --home /var/lib/mie --shell /usr/sbin/nologin mie
sudo mkdir -p /opt/mie /etc/mie /var/lib/mie
sudo git clone <your repository url> /opt/mie          # or copy the files
sudo cp /opt/mie/.env.example /etc/mie/mie.env
sudo chown -R mie:mie /var/lib/mie
sudo chown root:mie /etc/mie/mie.env && sudo chmod 640 /etc/mie/mie.env    # it holds your API keys
sudoedit /etc/mie/mie.env
python3 -c "import secrets; print(secrets.token_urlsafe(32))"              # use the output as APP_TOKEN
```

Check each provider before you start the service (this makes about two small requests per provider):

```bash
sudo -u mie env MIE_ENV_FILE=/etc/mie/mie.env MIE_DB=off python3 -m mie.smoke
```

## 3. Run it as a service (systemd)

```bash
sudo cp /opt/mie/deploy/mie.service /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/mie.service
sudo systemctl daemon-reload && sudo systemctl enable --now mie
sudo systemctl status mie && journalctl -u mie -f
systemd-analyze security mie            # review the sandboxing score
```

The unit runs as the unprivileged `mie` user, can write only `/var/lib/mie`, and reads its settings with MIE's own parser
(`MIE_ENV_FILE`), because systemd's `EnvironmentFile` does not strip inline `# comments`.

## 4. TLS reverse proxy

Use [`deploy/nginx.conf.example`](../deploy/nginx.conf.example) or [`deploy/Caddyfile.example`](../deploy/Caddyfile.example)
and set in `/etc/mie/mie.env`:

```
HOST=127.0.0.1
APP_TOKEN=<long random token>
MIE_ALLOWED_HOSTS=mie.example.com
MIE_TRUST_PROXY=1
MIE_TRUSTED_PROXIES=1
```

Four details decide whether this works and stays safe:

1. **Pass the original `Host`** (`$http_host` in nginx). MIE compares the browser's `Origin` with `Host` to refuse cross-site
   requests; a rewritten `Host` makes every browser request fail with `403 cross-origin request refused`.
2. **Replace `X-Forwarded-For`**, never append to it. MIE counts from the right, so with one proxy the last entry is the real
   client, but a proxy that appends hands an attacker the first entry. This protects the rate limit and the login lockout.
3. **Turn proxy buffering off** and allow long reads. Consensus and debate runs take minutes, and live progress uses
   server-sent events.
4. **Only expose the proxy's port** (443). Bind MIE to `127.0.0.1` and block its port in the firewall.

## 5. Data, backups and deleting things

| What | Where | Notes |
|---|---|---|
| Run history, per-call timings, usage counters | `MIE_DB` (SQLite, mode 0600) | Metadata only unless `STORE_CONTENT=1`. |
| Prompts and answers | the same file, **only** with `STORE_CONTENT=1` | Treat the file like the conversations it contains. |
| Cached answers | process memory only | Gone on restart; cleared by "delete everything". |
| API keys | `/etc/mie/mie.env` | Never in the database, logs or the browser. |

- **Backup:** `sqlite3 /var/lib/mie/mie.db ".backup '/backup/mie.db'"` (safe while running). Usage counters are rebuilt from this
  file, so restoring it restores your daily-cap accounting.
- **Delete history:** the dashboard button, or `curl -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json"
  -d '{"all": true}' https://mie.example.com/api/purge` (also clears the cache). Set `MIE_RETENTION_DAYS` for automatic cleanup.
- **Daily caps are shared:** `python -m mie.smoke` and `python -m mie.evaluate` record into the same database, and a running
  server notices their usage within about 30 seconds. Use `--no-record` to skip that.

## 6. Upgrading

```bash
cd /opt/mie && sudo -u mie git pull
python3 -m unittest discover -s tests -t .          # all tests should pass
sudo systemctl restart mie
sudo -u mie env MIE_ENV_FILE=/etc/mie/mie.env MIE_DB=off python3 -m mie.smoke
```

The database schema migrates itself and only ever adds. To roll back, `git checkout` the previous version and restart.

## 7. Monitoring

- `GET /api/health` (no token needed) returns `{"status": "ok", "providers": N}` for uptime checks.
- `GET /api/metrics?format=prometheus` (token needed) exposes per-provider calls, success ratio, latency and errors for
  scraping. The web page has a Dashboard section with the same data plus cache and workflow statistics.
- Logs go to the journal. They contain request paths, provider names, error kinds, timings and request ids, never prompts,
  answers, keys or query strings.

## 8. Troubleshooting

| You see | Cause and fix |
|---|---|
| `403 host not allowed` | The `Host` the client used is not in `MIE_ALLOWED_HOSTS`. Add it (host name only, no scheme). |
| `403 cross-origin request refused` | A proxy changed `Host`, or a different site is calling the API. Pass the original `Host`. |
| `401` on everything | Missing or wrong token (the page has a token field). Five bad tries lock that client out for 5 minutes (`429`). |
| `429 rate limit exceeded` | `MIE_RATE_LIMIT` / `MIE_CHAT_RATE_LIMIT`. Behind a proxy make sure `MIE_TRUST_PROXY=1`, otherwise every client looks like the proxy. |
| `503 too many concurrent requests` / connections | `MIE_MAX_CONCURRENT` / `MIE_MAX_CONNECTIONS`. |
| `422 ... looks like secrets` | The secret filter stopped a prompt. Remove the secret, or tick "send even if secrets are detected". |
| A provider is "cooling down" or "daily cap reached" | Health tracking, not a bug: see `/api/providers` for the reason and the time left. |
| Smoke says `lists this model as 'vendor/model'` | Set `<NAME>_MODEL` to exactly that id. |
| Consensus results look wrong | Run `python -m mie.evaluate`: the report shows whether the judge really judged or fell back to "most similar answer". |
| `ERROR: cannot listen on ...` | Another copy is running, or the port is taken: change `PORT`. |

## 9. Checklist before exposing it

- [ ] `APP_TOKEN` is 16+ random characters and not reused anywhere.
- [ ] `/etc/mie/mie.env` is readable only by root and the `mie` user.
- [ ] MIE listens on `127.0.0.1`; only the proxy's port 443 is open.
- [ ] `MIE_ALLOWED_HOSTS`, `MIE_TRUST_PROXY=1` and `MIE_TRUSTED_PROXIES` match your proxy.
- [ ] `STORE_CONTENT` is off unless you want a record of your conversations.
- [ ] You ran `python -m mie.smoke` and every provider you use says `OK`.
- [ ] You know each provider's free-tier terms; `<NAME>_RPD` / `<NAME>_TPD` are set below their real limits.
- [ ] Free tiers may use prompts for training: keep sensitive data out of them, or restrict requests to `no-training` providers.
