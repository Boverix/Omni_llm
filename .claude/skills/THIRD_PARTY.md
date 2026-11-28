# Third-party skills

The skills in this folder other than `analista-programmatore-mie` come from
https://github.com/alirezarezvani/claude-skills (MIT, see `LICENSE-claude-skills`),
bundle `engineering-skills` (`engineering-team/skills/`), commit d3cc4c6, plugin version 2.14.11.

Kept (relevant to an LLM orchestration backend): `ai-security`, `adversarial-reviewer`, `code-reviewer`,
`red-green-proof`, `security-pen-testing`, `senior-architect`, `senior-prompt-engineer`, `senior-security`, `tdd-guide`.
All were reviewed before install (no hooks, no auto-executed scripts, no exfiltration) and their scripts use only the
Python standard library, or import PyYAML optionally with a fallback. The other 25 skills of the bundle (cloud,
frontend, ML/CV, IoT, Stripe, MS365 ...) were removed as irrelevant or because they need third-party packages.
Skill text may still mention Docker, Node or pip packages as advice for other projects; this project stays stdlib-only.
To update or restore any of them, copy from the upstream repo.

## handoff
`handoff` comes from https://github.com/mattpocock/skills (`skills/productivity/handoff`, MIT, see
`LICENSE-mattpocock-skills`), commit bbadaa6. It is a single
markdown file and has to be invoked explicitly (`/handoff`).
