#!/usr/bin/env bash
# Round 1, phases 0-1 on the Mac, one job at a time: the head learning-rate check, then the readers.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs/composition
for arm in base-frozen-L24 base-frozen-L24-lr1e-3; do
  echo "=== $(date +%H:%M) train $arm"
  composition/train.sh "$arm" mps > "logs/composition/$arm.train.log" 2>&1 || echo "!!! $arm failed"
  jq -c '{acc: .clean.acc, nll: .clean.nll, n: .clean.n}' "runs/composition/$arm-dev/report.json" 2>/dev/null | sed "s/^/    $arm dev /"
done
composition/score.sh qwen3.5-0.8b-base qwen3.5-0.8b-base-cloze qwen3.5-0.8b qwen3.5-0.8b-cloze vega-u-0.8b
echo "=== $(date +%H:%M) phases 0-1 done"
