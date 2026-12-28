#!/usr/bin/env bash
# Body of the GitHub Action in action.yml. Keeps the exit code of `faultline gate`.
set -uo pipefail

read -ra command <<<"$FAULTLINE_COMMAND"
arguments=(
  --stack "$STACK" --checkpoint "$CHECKPOINT" --store "$STORE"
  --clean-episodes "$CLEAN_EPISODES" --out "$REPORT" --markdown "$GITHUB_STEP_SUMMARY"
)
if [ -n "$REFERENCE" ]; then
  arguments+=(--reference "$REFERENCE")
fi

if [ -n "${CLEAN_LIMIT:-}" ]; then
  arguments+=(--clean-limit "$CLEAN_LIMIT")
fi

rm -f "$REPORT" # an old report must not stand in for this run
"${command[@]}" gate "${arguments[@]}"
code=$?
case $code in
  0) verdict=passed ;;
  1) verdict=blocked ;;
  3) verdict=cannot_tell ;;
  *) verdict=error ;;
esac
# Without a report there was no verdict, whatever the exit code says.
if [ ! -f "$REPORT" ]; then
  verdict=error
  [ "$code" -ne 0 ] || code=2
fi
echo "verdict=$verdict" >>"$GITHUB_OUTPUT"
if [ "$verdict" != passed ]; then
  echo "::error title=FaultLine gate::${verdict/_/ }"
fi
exit "$code"
