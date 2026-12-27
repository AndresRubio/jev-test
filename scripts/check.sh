#!/bin/sh
# The one check command, for people, agents and CI: lint, format and unit tests.
set -eu
cd "$(dirname "$0")/.."

paths="src tests scripts eval examples"
uv run --locked ruff check $paths
uv run --locked ruff format --check $paths
uv run --locked pytest
