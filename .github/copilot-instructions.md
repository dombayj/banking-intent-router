# Copilot instructions

Follow the rules in `AGENTS.md` at the repository root: it is the single source of
truth for this project's commands, rules, security and style. The most important ones:

- The test set is only for final numbers; tune everything on the validation split.
- Never read, print or commit `.env`, and never hard-code secrets.
- Do not commit `data/`, `models/`, `mlruns/` or `cache/`.
- Do not change `THRESHOLD` in `app/main.py`.
- Run `pytest tests/` before saying a change works, and report failures honestly.
- Do not make paid API calls (there is no OpenAI credit).
