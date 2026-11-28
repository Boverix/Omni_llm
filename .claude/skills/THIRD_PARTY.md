# Third-party skills

The skills in this folder other than `analista-programmatore-mie` come from
https://github.com/alirezarezvani/claude-skills (MIT, see `LICENSE-claude-skills`),
bundle `engineering-skills` (`engineering-team/skills/`), commit d3cc4c6, plugin version 2.14.11.

They were reviewed before install (no network exfiltration, no hooks, no auto-executed scripts; the only network code is
`senior-backend/scripts/api_load_tester.py`, which requests a URL you give it). Most target web/cloud stacks and are not
relevant to this stdlib-only Python project; delete any you do not want. To update, re-copy from the upstream repo.
