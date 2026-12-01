#!/usr/bin/env bash
# Train one composition arm with the patched vendor/kev (composition/kev.patch) -> runs/composition/<arm>.
# Usage: composition/train.sh <arm> [mps|cuda] (default mps: every round-1 arm runs on the Mac). Arms and recipe: composition/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
arm=$1; device=${2:-mps}

BASE_REV=dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68   # Qwen3.5-0.8B-Base, Kev-0.8B's pin
CHAT_REV=2fc06364715b967f1860aea9cf38778875588b17   # Qwen3.5-0.8B, Vega-0.8B's reader
SNAP=0.05,0.1,0.25,0.5,0.75

# arm id: <reader>-<adaptation>-L<layer>[-s<seed>][-lr<lr>]
[[ $arm =~ ^(base|chat)-(frozen|qv|all)-L([0-9]+)(-s([0-9]+))?(-lr([0-9.e-]+))?$ ]] || { echo "bad arm id: $arm" >&2; exit 2; }
reader=${BASH_REMATCH[1]}; adapt=${BASH_REMATCH[2]}; layer=L${BASH_REMATCH[3]}
seed=${BASH_REMATCH[5]:-2}; lr=${BASH_REMATCH[7]:-1e-4}
case $reader in
  base) model=Qwen/Qwen3.5-0.8B-Base; rev=$BASE_REV ;;
  chat) model=Qwen/Qwen3.5-0.8B; rev=$CHAT_REV ;;
  *) echo "bad reader: $reader" >&2; exit 2 ;;
esac
case $adapt in
  frozen) lora=(--lora 0) ;;
  qv) lora=(--lora 16 --lora_targets qv) ;;
  all) lora=(--lora 16 --lora_targets all) ;;
  *) echo "bad adaptation: $adapt" >&2; exit 2 ;;
esac
read_layer=${layer#L}
# Kev-0.8B stage-1 recipe (vendor/kev/runs/q35-08b): 2 epochs, batch 8 x 1, lr 1e-4, p_none_pair 0.25; bf16 autocast on CUDA
prec=(); [[ $device == cuda ]] && prec=(--dtype bf16)
ckpt=(); [[ $adapt != frozen ]] && ckpt=(--checkpointing 1)   # memory only, same math
snap=(); [[ $arm == base-frozen-L24 || $arm == base-all-L24 ]] && snap=(--snapshot_fractions $SNAP)

out=$ROOT/runs/composition/$arm
mkdir -p "$ROOT/runs/composition"
cd vendor/kev
uv run --project "$ROOT" python -m kev.train --suite evals/v7/decision-v7 --base "$model" --base_revision "$rev" \
  "${lora[@]}" --read_layer "$read_layer" --epochs 2 --batch 8 --accum 1 --lr "$lr" --p_none_pair 0.25 --seed "$seed" \
  ${prec[@]+"${prec[@]}"} ${ckpt[@]+"${ckpt[@]}"} ${snap[@]+"${snap[@]}"} --device "$device" --out "$out"
# capability covariate: decision-v7 development (never the test partition)
uv run --project "$ROOT" python -m kev.benchmark --run "$out" --suite evals/v7/decision-v7 --device "$device" --out "$out-dev"
