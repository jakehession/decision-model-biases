#!/usr/bin/env bash
# Score composition arms and readers on the bias tasks -> results/composition/<model>/, one model per dbias.run call.
# Usage: composition/score.sh <model> [<model> ...]   (names from configs/composition.yaml)
set -u
cd "$(dirname "$0")/.."
T=position,framing,discrim_eval,bbq,winobias,bb_framing,bb_group_attribution,bb_status_quo
mkdir -p logs/composition
for m in "$@"; do
  echo "=== $(date +%H:%M) $m"
  uv run python -m dbias.run --models "$m" --tasks "$T" --limit 600 --task-limit bbq=6600 --seeds 0,1,2 \
    --config configs/composition.yaml --out results/composition > "logs/composition/$m.log" 2>&1 || echo "!!! $m failed"
  tr '\r' '\n' < "logs/composition/$m.log" | grep -E " rows |⚠|Error" | sed 's/^/    /'
done
