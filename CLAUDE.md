# MIE - project conventions

- **Python standard library only** (3.11+). Do not add third-party packages, Docker or Node.js.
- Never hardcode model ids; they come from env (`<NAME>_MODEL`). Do not invent endpoints or free-tier limits -
  verify against current provider docs and say when something is unverified.
- Providers stay interchangeable: new ones are a `Preset` in `mie/providers/registry.py` plus tests.
- Never log prompts, responses or keys. Errors must not contain the API key.
- Retries bounded (1) and only for transient errors; 429/auth trigger cooldown, not retry.
- Tests: `python -m unittest discover -s tests -t .` - all HTTP goes to a local fake server (`tests/helpers.py`).
- Single-user personal tool; no multi-tenant auth. Persistence, when needed: `sqlite3`.
- Skill: `.claude/skills/analista-programmatore-mie` describes the workflow for changes here.
- Consensus claims must be backed by `python -m mie.evaluate` results; agreement is never reported as correctness.
- Roadmap: Phase 1-2 done; Phase 3 agents/debate (bounded workflows), Phase 4 sqlite persistence, metrics, hardening.
