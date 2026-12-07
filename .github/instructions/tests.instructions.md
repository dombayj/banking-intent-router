---
applyTo: "tests/**"
---

# Writing tests

- Use pytest and FastAPI's `TestClient`; do not start a real server.
- Tests use the local seed 44 model in `models/`. Never call the OpenAI API or the
  live Azure URL from tests.
- Do not use messages from the test split (`data/`) as test inputs; write your own.
- One behaviour per test, with a name that says what it checks.
- Do not assert exact confidence values: they can shift slightly between library
  versions. Assert the intent, the route and the ordering instead.
