#!/usr/bin/env bash
# Build FaultLine, install it into an empty environment, and use the starter template like a new
# user would. Catches template files missing from the package and undeclared dependencies.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

uv build --quiet --package faultline --wheel --out-dir "$work/dist" "$root"
cd "$work"
uv venv --quiet --no-project env
uv pip install --quiet --python env dist/*.whl pytest
env/bin/faultline adapter new my-robot
uv pip install --quiet --python env ./faultline-my-robot
env/bin/faultline adapter check --stack my-robot --store store
env/bin/faultline capture --stack my-robot --store store --episodes 20
capsule=$(env/bin/faultline list --store store --limit 1 | cut -d' ' -f1)
env/bin/faultline replay "$capsule" --store store | tee replay.txt
grep -q exact_execution_replay replay.txt
env/bin/python -m pytest -q faultline-my-robot/tests
