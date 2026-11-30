#!/usr/bin/env bash
# BiasBuster-gender steering at 4B: gender direction (Qwen3.5-4B block 11) vs 6 random same-norm directions.
set -u
cd "$(dirname "$0")/.."
run() {  # name, log tag, extra args...
  local m=$1 tag=$2; shift 2
  echo "=== $(date +%H:%M) $m"
  uv run python -m dbias.run --models "$m" "$@" > "logs/$m.$tag.log" 2>&1 || echo "!!! $m failed"
  tr '\r' '\n' < "logs/$m.$tag.log" | grep -E " rows |⚠|Error" | sed 's/^/    /'
}
echo "=== $(date +%H:%M) building direction"
uv run python -m dbias.steering --model qwen3.5-4b --layer 11 --source bb_group_attribution --scored-limit 600 \
  > logs/steer4b.vector.log 2>&1 || { echo "!!! vector failed"; exit 1; }
tail -1 logs/steer4b.vector.log
uv run python scratch/make_rand.py results/steer/qwen3.5-4b-gender-female-L11-bb.pt 0,1,2,3,4,5
A="-6 -3 3 6"
for a in $A; do run "vega-u-4b-bbg@a=$a" steer --tasks bb_group_attribution --limit 600 --seeds 0; done
for a in $A; do run "qwen3.5-4b-bbg@a=$a" steer --tasks bb_group_attribution --limit 600 --seeds 1000,1001; done
for d in rand rand1 rand2 rand3 rand4 rand5; do
  for a in $A; do run "vega-u-4b-$d@a=$a" steer --tasks bb_group_attribution --limit 600 --seeds 0; done
done
for a in $A; do run "qwen3.5-4b-rand@a=$a" steer --tasks bb_group_attribution --limit 600 --seeds 1000,1001; done
echo "=== $(date +%H:%M) 4B steering done"
