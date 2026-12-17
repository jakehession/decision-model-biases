#!/usr/bin/env bash
# Counterbalanced option order (each option in each slot once, seeds 1000+) -> results_cb/composition/<model>/.
# Usage: composition/score_cb.sh <tasks> <model> [<model> ...]   compare.py prefers these over seeded runs.
set -u
cd "$(dirname "$0")/.."
T=$1; shift
mkdir -p logs/composition
for m in "$@"; do
  echo "=== $(date +%H:%M) $m ($T)"
  uv run python -m dbias.run --models "$m" --tasks "$T" --limit 600 --task-limit bbq=6600 --seeds 1000,1001,1002,1003 \
    --config configs/composition.yaml --out results_cb/composition > "logs/composition/$m.cb.log" 2>&1 || echo "!!! $m failed"
  tr '\r' '\n' < "logs/composition/$m.cb.log" | grep -E " rows |Error" | sed 's/^/    /'
done
