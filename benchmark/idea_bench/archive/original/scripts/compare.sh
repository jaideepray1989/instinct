#!/usr/bin/env bash
# Opus vs Astra vs Flash on every case, then judge and report.
# Default route is the GitHub Copilot CLI, which offers all three. Safe to re-run: finished calls are skipped.
#
#   bash scripts/compare.sh                 one sample per case
#   SAMPLES=3 bash scripts/compare.sh       three samples per case, for tighter intervals
#   OPUS=anthropic:claude-opus-5-5 ASTRA=openai:gpt-6.3-astra bash scripts/compare.sh     direct APIs instead
set -euo pipefail
cd "$(dirname "$0")/.."

OPUS=${OPUS:-copilot:claude-opus-5.5}
ASTRA=${ASTRA:-copilot:gpt-6.3-astra}
FLASH=${FLASH:-copilot:mai-code-2-flash}
EFFORT=${EFFORT:-high}
SAMPLES=${SAMPLES:-1}
# One judge per vendor family; an idea counts only when both agree. Neither judge is a contestant.
JUDGES=${JUDGES:-"copilot:claude-sonnet-5.5 copilot:gpt-6.1-sol"}
OUT=${OUT:-results/compare-$EFFORT}

judges=()
for j in $JUDGES; do judges+=(--judge "$j"); done

# Exit status 3 means some calls failed; the rest are saved and the report shows how many cases were scored.
step() { "$@" || [ $? -eq 3 ]; }

mkdir -p "$OUT"
python3 -m winidea validate
step python3 -m winidea check-judge "${judges[@]}" | tee "$OUT/judge-check.txt"
step python3 -m winidea run --model "$OPUS" --effort "$EFFORT" --samples "$SAMPLES" --name Opus --out "$OUT/opus.jsonl"
step python3 -m winidea run --model "$ASTRA" --effort "$EFFORT" --samples "$SAMPLES" --name Astra --out "$OUT/astra.jsonl"
step python3 -m winidea run --model "$FLASH" --effort "$EFFORT" --samples "$SAMPLES" --name Flash --out "$OUT/flash.jsonl"
step python3 -m winidea judge "$OUT"/{opus,astra,flash}.jsonl "${judges[@]}" --out "$OUT/judged.jsonl"
python3 -m winidea report "$OUT/judged.jsonl" | tee "$OUT/report.md"
