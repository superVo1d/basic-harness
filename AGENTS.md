# Repository Guidelines

## Project Structure

- `agent/` contains the Python package. The CLI starts through `agent/__main__.py` and `agent/cli.py`. The HTTP server starts through `agent/server.py`, with handlers in `agent/routes/` and request and response models in `agent/schemas/`.
- Put built-in tools in `agent/tools/`, database access in `agent/repos/`, and SQL migrations in `agent/migrations/`.
- Tests and fixtures live in `tests/` and `tests/fixtures/`. Deployment configuration and instructions live in `deploy/`. Local session and workspace data lives under `data/`.

## Build, Test, and Development

- Use Python 3.12 or newer. Run `uv venv` and `uv pip install -e .` to set up the editable package.
- Run `.venv/bin/python -m agent --session_id test` to start a named CLI session.
- Run `make run` to start the HTTP server on port 8642. Override the bind address or port with `make run HOST=127.0.0.1 PORT=8080`.
- Run `make test` for the full suite. Use `make docker-build` to build the local image, or `make up` and `make down` to start and stop the Compose stack.

## Coding Style and Testing

Use four spaces for indentation, `snake_case` for Python modules and functions, and `PascalCase` for classes. Aim for 88 columns. The pre-commit configuration uses Ruff and autopep8. Run `pre-commit run --all-files` if pre-commit is installed.

Tests use Python’s `unittest`. Name test modules and methods with the `test_` prefix. Run a focused module with `.venv/bin/python -m unittest tests.test_session`. Add regression tests for behavior changes. The repository configures no coverage threshold.

## Commits and Pull Requests

Git history contains one commit, `Initial commit: local agent loop`. Use a short, descriptive subject. In pull requests, summarize the behavior change, list the checks you ran, and link the related issue when available. Call out configuration changes or migration steps that reviewers need to verify.

Keep local credentials and runtime data out of commits. Use `.env.example` and `deploy/secrets.example/` as configuration references.
