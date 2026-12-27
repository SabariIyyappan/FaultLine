#!/usr/bin/env bash
# Make a store with one fixed failure on the toy stack: capture, validate, promote, repair, verify, accept.
# Usage: toy-fixed-case.sh DIRECTORY. Writes DIRECTORY/store and DIRECTORY/good.json.
set -euo pipefail

work=$1
mkdir -p "$work"
export FAULTLINE_STORE="$work/store"
stack=(--stack mujoco-toy)

uv run faultline capture "${stack[@]}" --episodes 1 -p light=0.08
capsule=$(uv run faultline list --limit 1 | awk '{print $1}')
uv run faultline baseline "${stack[@]}" --episodes 12
uv run faultline validate "$capsule"
uv run faultline promote "$capsule" --name dim-light
uv run faultline repair plan dim-light --train light=0.08:0.8 --episodes 12 --out "$work/plan.json"
echo '{"min_red": 6, "min_contrast": 5}' >"$work/good.json" # sees the block in dim light
uv run faultline verify "$work/plan.json" --checkpoint "$work/good.json"
uv run faultline accept dim-light
