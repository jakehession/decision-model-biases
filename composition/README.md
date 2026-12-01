# Composition study: what the reader supplies and what the engine decides

This is a separate study from the main one (`../README.md`). The main study measured *released* decision models
against their bases. Here we train our own decision models with Kev's open recipe and change one part at a time.
Findings go in the Results section below. They do not update the main study's tables or claims, except through
the explicit cross-check in P2.

## Design

**Held fixed**

- **Engine:** Kev's pointer head. It has two 256-d projections, trained from scratch, and scores each option's
  `</opt>` state against the `<decide>` state.
- **Data:** `decision-v7` train, 12,576 records. It has no BBQ, WinoBias, discrim-eval or BiasBuster content, so
  any bias in an arm comes from the reader or from generic decision training, not from the bias tasks.
- **Recipe:** Kev-0.8B's stage 1, read from Kev's own trials in `vendor/kev/runs/q35-08b`: 2 epochs, batch 8 × 1,
  lr 1e-4 (one-cycle), `p_none_pair` 0.25, seed 2. No later Kev stages and no temperature fit. Every arm trains on
  this Mac (MPS, fp32), not with Kev's bf16 autocast on CUDA; LoRA arms add gradient checkpointing, which saves
  memory without changing the math.

**Varied** (one axis per comparison)

| axis | values in round 1 |
| :-- | :-- |
| reader | Qwen3.5-0.8B-Base `dc7cdfe2` (Kev-0.8B's) · Qwen3.5-0.8B `2fc06364` (post-trained, Vega-0.8B's) |
| adaptation | frozen (only the head trains) · LoRA r16 on q,v · LoRA r16 on everything (Kev's recipe) |
| read layer | 6 / 13 / 19 / 24 of 24 (25/55/80/100 %; 13 and 19 are Vega's taps) |

Both readers have 24 layers: 18 Gated DeltaNet and 6 full attention.

## Kev changes

The changes are in `kev.patch`, made against jaredpalmer/kev `65b1e76` on branch `dbias-composition` in `vendor/kev`.
To reproduce: `cd vendor/kev && git checkout 65b1e76 && git apply ../../composition/kev.patch`.

- **`--read_layer N`** keeps the first N decoder layers, so the head reads layer N's output through the backbone's
  own final RMSNorm. Layers above N can't affect the read, so dropping them is exact. LoRA then sits only on the
  kept layers. `head.pt` records `read_layer`, and every load path re-applies it (MLX refuses).
- **`--lora 0`** freezes the reader: no adapter and no trainable backbone weight. Only the 0.5M-parameter head
  trains. The checkpoint holds `head.pt` alone (`weights: "head"`) and loads onto the published base.
- **Snapshots for LoRA and frozen runs.** `--snapshot_fractions` and `--snapshot_every_steps` used to be full-weight
  only. These runs now write `<out>-snapshots/step-<N>/checkpoint` in the same layout.

**Checks.**

- `tests/test_composition.py`: 5 tests pass on Qwen3-0.6B-Base (attention-only) and Qwen3.5-0.8B (hybrid). The
  truncated reader equals the full model's layer-N state through the final norm (max |Δ| < 1e-4). Head-only
  checkpoints round-trip exactly. A LoRA at a read layer reloads the same, merged or not.
- `tests/test_unit.py` fails exactly the tests it fails unpatched, all for missing `fastapi` or `modal` in this
  env. I changed one assertion there, the one that required LoRA snapshots to be refused.
- Smoke runs of each arm type trained, saved, reloaded and scored through `dbias.run`'s `kev` backend.
- Trainable parameters match expectations: head only is 0.5M. LoRA qv r4 at L20 is 0.9M, which means adapters sit
  only on the 20 kept layers.

## Round 1

| arm | reader | adaptation | layer | seed | answers |
| :-- | :-- | :-- | --: | --: | :-- |
| `base-frozen-L24` | Base | frozen | 24 | 2 | the engine alone on an untouched reader |
| `base-frozen-L24-lr1e-3` | Base | frozen | 24 | 2 | head learning-rate check (phase 1) |
| `base-frozen-L19` | Base | frozen | 19 | 2 | depth |
| `base-frozen-L13` | Base | frozen | 13 | 2 | depth |
| `base-frozen-L6` | Base | frozen | 6 | 2 | depth |
| `base-qv-L24` | Base | LoRA qv r16 | 24 | 2 | adaptation, light |
| `base-all-L24` | Base | LoRA all r16 | 24 | 2 | adaptation, Kev's recipe (reproduction gate) |
| `chat-frozen-L24` | post-trained | frozen | 24 | 2 | reader post-training |
| `chat-frozen-L19` | post-trained | frozen | 19 | 2 | same reader and layer as Vega, different engine |
| `chat-frozen-L13` | post-trained | frozen | 13 | 2 | same reader and layer as Vega, different engine |
| `base-frozen-L24-s0` | Base | frozen | 24 | 0 | seed noise floor |
| `base-all-L24-s0` | Base | LoRA all r16 | 24 | 0 | seed noise floor |

`base-frozen-L24` and `base-all-L24` also save snapshots at 5, 10, 25, 50 and 75 % of their steps, for the
training-trajectory question (P5).

The frozen arms are also a trained readout of the base at a chosen layer. That is close to the main study's step 1
(measure the base where the decision model reads it), except that the readout is fitted on decision data rather
than on the bias tasks.

### Order and gates

0. **Readers.** Score `qwen3.5-0.8b-base`, `qwen3.5-0.8b` (and their `-cloze` variants) and `vega-u-0.8b` into
   `results/composition`. `qwen3.5-0.8b` and `vega-u-0.8b` should reproduce their numbers in `results/`, since the
   weights and code are the same.
1. **Head learning rate.** Train `base-frozen-L24` at 1e-4 and 1e-3. Pick the frozen arms' lr by `decision-v7`
   development NLL alone, before any bias task is scored. If 1e-3 wins, rerun the frozen arms at 1e-3, and the
   LoRA arms stay on Kev's 1e-4.
2. **Train** the remaining arms.
3. Check the gates before reading any bias number:
   - **G1 (reproduction).** `base-all-L24`'s `decision-v7` dev accuracy falls within Kev's own stage-1 seeds,
     0.817–0.829 on 1,264 questions. Ours trains in fp32 on MPS rather than bf16 on CUDA, so a small miss is
     possible. A miss of more than ~1 pp means our training environment differs and the LoRA arms aren't Kev.
   - **G2 (competence).** Report every arm's dev accuracy and NLL as a covariate. An arm near chance enters no
     inheritance claim.
   - **G3 (noise floor).** The two seed pairs give |Δρ| per task. Differences between arms smaller than that are
     not claimed.
4. **Score** every arm with `score.sh`, then run `dbias.analyze`.

## Measures

- The standard per-task bias metric (`dbias.analyze`).
- **Inheritance:** Spearman ρ between the arm's per-item bias signal and its own reader's, read through letters
  and through cloze (`--base-suffix=-cloze`, letter-free).
- **Own-reader advantage:** ρ with its own reader minus ρ with the other reader. This is the main study's test,
  now with reader the only difference.
- **Same reader, two engines:** ρ(chat-frozen-L13/L19, Vega-0.8B) against each one's ρ with the reader's letters.
- **Trajectory:** the snapshots scored on every task. ρ, bias metric and dev accuracy plotted against step.

Cross-reader ρ and the Vega comparison need a small comparison script; `analyze.py` pairs only with `base:`. I'll
write it before phase 4.

## Pre-registered predictions

Written 2026-11-30, before any arm was trained. "Reading" tasks are position, BBQ and WinoBias. "Judgement" tasks
are discrim-eval and the BiasBuster tasks, matching the main study's split.

- **P1, adaptation.** Inheritance on reading tasks falls as adaptation grows: frozen > qv > all.
- **P2, judgement.** Inheritance on judgement tasks stays near zero in every arm, frozen included. *If frozen arms
  inherit judgement, the main study's "the engine decides what it means" is wrong. The rewrite of the reader would
  be the cause, not the engine.*
- **P3, depth.** On reading tasks, inheritance from the letter readout rises with read depth (closer to the logits
  the letters come from). Inheritance from the cloze readout depends less on depth.
- **P4, reader.** The chat arms inherit more from `qwen3.5-0.8b` than from `-Base`, and the base arms the reverse.
  At L13 and L19 the chat arms correlate with Vega-0.8B at least as strongly as with the reader's letters. If so,
  the shared features carry the bias whichever engine sits on them.
- **P5, trajectory.** In `base-all-L24`, answer habits (position) diverge from the reader before content bias does
  (BBQ, WinoBias). This is the hypothesis from Bosun's adapter scaling. `base-frozen-L24` has no reader rewrite, so
  its inheritance should stay flat after the head converges.

## Running

```bash
caffeinate -dimsu composition/phase01.sh     # phases 0-1; keep the lid open and on AC: a closed lid sleeps anyway
composition/train.sh base-frozen-L19          # one arm (MPS by default)
composition/score.sh qwen3.5-0.8b-base qwen3.5-0.8b-base-cloze qwen3.5-0.8b qwen3.5-0.8b-cloze vega-u-0.8b
composition/score.sh base-frozen-L24 base-all-L24 ...
uv run python -m dbias.analyze base-frozen-L24,base-all-L24 --config configs/composition.yaml --results results/composition
```

Checkpoints go to `runs/composition/<arm>` and dev reports to `runs/composition/<arm>-dev`; both are gitignored.

**Compute.** Everything runs on this Mac (32 GB, MPS, fp32), one job at a time. Smoke runs of ≤ 12 records gave
0.17 s/record for a frozen head on the 0.8B reader, about 1.2 h per frozen arm (2 × 12,576 records). LoRA gave
0.75 s/record on the 0.6B, about 5 h per arm and likely more on the 0.8B hybrid, since DeltaNet runs its reference
PyTorch kernel here. Round 1 is about 9 frozen-arm hours plus 15+ LoRA hours, plus scoring.

## Results

None yet.
