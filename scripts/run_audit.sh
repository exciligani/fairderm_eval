#!/usr/bin/env bash
set -euo pipefail

# Offline demonstration: build a synthetic manifest, run the offline surrogate,
# audit the three pillars, and render the report. No network or credentials needed.
OUT=${1:-runs/demo}
mkdir -p "$OUT"

python -m fairderm_eval synth --out "$OUT/manifest.csv" --n 240 --seed 7
python -m fairderm_eval elicit --manifest "$OUT/manifest.csv" --model offline --prompt p4 \
    --out "$OUT/responses.jsonl" --seed 7
python -m fairderm_eval audit --responses "$OUT/responses.jsonl" --dataset ddi \
    --out "$OUT/audit.json"
python -m fairderm_eval report --audit "$OUT/audit.json" --out "$OUT/report.md"

# Real providers (requires the 'providers' extra and API credentials in the environment):
#   python -m fairderm_eval elicit --config configs/experiment/main.gin --out "$OUT/gpt41.jsonl"
#   python -m fairderm_eval audit  --config configs/experiment/main.gin \
#       --responses "$OUT/gpt41.jsonl" --out "$OUT/gpt41_audit.json"
echo "report written to $OUT/report.md"
