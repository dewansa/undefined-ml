#!/usr/bin/env bash
# Run before every commit: lint, format, types, tests.
set -euo pipefail
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -q
