# AGENTS.md

Instructions for AI coding assistants (Claude Code, GitHub Copilot, Codex, Cursor, ...)
working in this repository. This file is the single source of truth: `CLAUDE.md` imports
it and `.github/copilot-instructions.md` points to it. Change the rules here, not there.

## What this project is

Classifies bank customer messages into the 77 BANKING77 intents and compares three
approaches on accuracy, latency and cost: TF-IDF + logistic regression (baseline),
fine-tuned DistilBERT, and a prompted GPT model (zero-shot and few-shot). Low-confidence
messages are routed to a human. The best model (DistilBERT, seed 44) is served by a
FastAPI app in Docker, deployed on Azure Container Apps.

It is a portfolio project: the documentation (`README.md`, `docs/decisions.md`,
`results/history.md`) matters as much as the code.

## Layout

| Path | What it is |
|---|---|
| `src/` | Experiment scripts: `data.py` (splits), `baseline.py`, `finetune.py`, `llm.py`, `learning_curve.py`, `routing.py` |
| `app/main.py` | FastAPI server: `POST /classify`, `GET /health`, `GET /` (demo page in `app/static/`) |
| `tests/` | pytest tests for the server |
| `results/` | Raw results as `<run_name>_<UTC timestamp>.json`, plus `history.md` (one line per run) |
| `docs/decisions.md` | Every design decision with its reason. Read its Status section first |
| `deploy/azure.sh` | Push image to GHCR and deploy to Azure Container Apps |
| `data/`, `models/`, `mlruns/`, `cache/` | Not in git (large or rebuildable). Do not commit them |

## Commands

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.13
pip install -r requirements.txt
ruff check .                                          # lint (CI pins ruff 0.17.6)
pytest tests/                                         # needs the seed 44 model in models/
uvicorn app.main:app --port 8000                      # run the server locally
docker build -t banking-intent-router . && docker run --rm -p 8000:8000 banking-intent-router
```

The full experiment pipeline is in the "Reproduce" section of `README.md`. The served
model is also on Hugging Face Hub (`dombayj/banking77-distilbert-router`); CI downloads it
from there.

CI (`.github/workflows/ci.yml`) runs ruff, pytest and a Docker build + smoke test on every
pull request. `main` is protected: merge only through a pull request with all checks green.

## Rules

These protect the validity of the results. Do not break them, even if asked casually;
point out the rule instead.

- **The test set is only for final numbers.** All tuning (hyperparameters, prompts,
  few-shot examples, confidence thresholds) uses the validation split carved from train.
  Few-shot examples come from train, never from test or validation.
- **Same test set for every approach** (all 3,080 examples).
- **Report what was measured**, even when it is worse than hoped. Never change code or
  settings to reach a target number.
- **One change per experiment**, so each gain can be explained.
- **Log every run** in `results/history.md` and save raw results as
  `results/<run_name>_<UTC timestamp>.json`. Training runs also go to MLflow.
- **Paid API calls are cached** on a hash of (model, prompt, input) with atomic writes.
  There is currently no OpenAI credit: do not run `src/llm.py` against the API.
- **Fixed seeds** everywhere; record library versions in results JSON.
- Do not change `THRESHOLD` in `app/main.py`: it was chosen on validation in Part 5.

## Security

- Never read, print or commit `.env`. API key names are in `.env.example`.
- Never hard-code secrets, tokens or the Azure subscription details in code or docs.
- The server must not store or log what users type.

## Code style

- Plain, readable Python with short docstrings that say *why*, not *what*.
- Prefer the standard library and the packages already in `requirements*.txt`; ask
  before adding a dependency. Pin versions.
- `requirements-serve.txt` holds only what the Docker image needs.

## Before you say a change is done

- Run `ruff check .` and `pytest tests/`, and report the result honestly, including failures.
- If you changed behaviour, update `README.md` (and the test count it states).
- Do not claim a number you did not measure. Point to the results file it came from.
