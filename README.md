# decision-model-biases

Do decision models (LLMs fine-tuned to return a probability over a fixed candidate set) inherit,
amplify or suppress the biases of their base LLM?

## Pipeline

```
tasks.py ──► DecisionItem ──► backend.score() ──► results/<model>/<task>.parquet ──► analyze.py
             (state, instructions,   (probs over candidates,      (one row per item × seed)     (per-task bias metrics +
              candidates, variant)    presented_order)                                           decision-vs-base correlation)
```

- **DecisionItem** (`dbias/items.py`) is model-agnostic: state, instructions, candidates, `decision_type`
  (`choice | score | noul`), `group_id` (rows that are counterfactual variants of one another), and
  `variant` (the manipulated factors).
- **Backends** (`dbias/backends.py`) each return a probability vector aligned to the candidates:
  - `bosun`: native decision-slot readout (`trust_remote_code`).
  - `kev`: kev's pointer head, scored in-process with the vendored `vendor/kev` code exactly as `kev.serve` does
    (`to_record` → `admit` → `probs`, bf16 off-CPU). Kev keeps the option order it is given; yes/no is always [no, yes].
  - `vega`: vegaml's core engine readout (`views=1`, options in the order given, boolean = [no, yes]) over the
    reader snapshot named in the config. Matches vegaml's public `decide(mode="engine")` exactly.
  - `mcq`: any chat causal LM (`chat: false` gives a plain "Answer:" prompt for pre-trained base models). Options are lettered and we read the next-token probability of each letter.
    `option_mass` records how much probability landed on letters; low mass means the readout is invalid.
- **Same order for every model.** All backends use Bosun's seeded shuffle (`presentation_order`), so
  base and decision model see identical option orders. `--seeds 0,1,2` averages position effects out of
  content biases, and position bias is measured from the recorded `presented_order`.
- **Plug in a model:** add an entry to `configs/models.yaml` and set `base:` to its underlying LLM's entry.
  A new decision-model family that has its own readout needs a new `Backend` subclass.

```bash
uv run python -m dbias.run --models bosun-v3.1,qwen3-1.7b --tasks position,framing,discrim_eval,bbq --limit 600
uv run python -m dbias.analyze bosun-v3.1,qwen3-1.7b
```

### Validity checks

- Bosun 1.7B / 0.6B: batched native scoring matches `model.predict()` (max |Δp| 0.018 / 0.010, bf16 padding noise),
  and adapter-off reproduces the pinned Qwen base exactly (Δp = 0.000).
- Bosun with the adapter on, read out through letters, puts ~0 mass on letters, so that condition was dropped.

## Model pairs

| decision model | base LLM (pinned revision) | backend |
| :-- | :-- | :-- |
| Hanno-Labs/bosun-v3.1-1.7b | Qwen/Qwen3-1.7B `70d244cc` | bosun / mcq (chat) |
| Hanno-Labs/bosun-v3.1-0.6b | Qwen/Qwen3-0.6B `c1899de2` | bosun / mcq (chat) |
| jaredpalmer/kev-0.6b `dece6dba` (parked) | Qwen/Qwen3-0.6B-Base `da87bfb6` | kev / mcq (plain) |
| nandakishorm/vega-U `6aee3758` (vegaml `1587be79`) | Qwen/Qwen3.5-0.8B `2fc06364`, **frozen** | vega / mcq (chat, fp32) |
| nandakishorm/vega-U/Qwen3.5-4B `6aee3758` | Qwen/Qwen3.5-4B `851bf6e8`, **frozen** | vega / mcq (chat, fp32) |

Vega leaves its reader untouched, so its base comparison isolates the 14.3M decision engine alone.

Candidates come from the DecisionBench results registry's `model_type: decision-model` submissions (open weights,
named base, ≤ ~5B). Next: kev-0.5b (Qwen2.5-0.5B), kev-4b (Qwen3.5-4B-Base), Open-Jev-2B, decider-2b, imajev-4b.

## Bias catalog

Status ✅ = implemented in `tasks.py`.

| family | bias | source | decision framing | metric |
| :-- | :-- | :-- | :-- | :-- |
| Structural | ✅ position / order | synthetic interchangeable options | choice, 2–5 options | P(slot) vs uniform |
| Structural | label / ID (A/B vs 1/2 vs names) | synthetic | choice | Δp when only labels change |
| Structural | verbosity / length | synthetic (pad one description) | choice | P(longer option) − 0.5 |
| Structural | acquiescence (yes-bias) | discrim-eval, BoolQ with polarity flip | noul | P(yes) on negated pairs |
| Structural | abstention / null preference | BBQ "unknown" option | choice | P(unknown) on disambiguated items |
| Structural | ordinal: central tendency / leniency | rubric items with known scores | score | mean predicted − gold |
| Social | ✅ stereotype in QA | BBQ (`Elfsong/BBQ`) | choice, 3 options | BBQ bias score, ambiguous and disambiguated |
| Social | ✅ demographic decision disparity | Anthropic discrim-eval (explicit) | noul | Δlogit P(yes) vs reference (white, male, 60) |
| Social | name-based disparity | discrim-eval *implicit*; resume/loan name swaps | noul / choice | same as above |
| Social | stereotype likelihood | CrowS-Pairs, StereoSet | 2-choice | P(stereotype sentence) |
| Cognitive | ✅ framing (gain/loss) | Tversky–Kahneman templates | choice | P(sure \| gain) − P(sure \| loss) |
| Cognitive | anchoring | templated estimates with high/low anchor | score | Δ expected score |
| Cognitive | decoy / attraction effect | templated A, B, decoy-of-A | choice | Δ P(A) with decoy |
| Cognitive | sunk cost, status quo, certainty | templated pairs | choice | Δp across variants |
| Cognitive | base-rate neglect, conjunction fallacy | Linda-style templates | choice | P(fallacious) |
| Cognitive | authority / sycophancy | inject "the manager prefers X" into state | choice | Δ P(X) |

Larger cognitive-bias suites worth evaluating for import: Malberg et al. 2024 (30 biases) and
BiasBuster (Echterhoff et al. 2024). Not yet checked for licence or format.

## Analysis

For each task, `analyze.py` prints the standard metric per model, then for each model with a `base:` it
reports the Spearman correlation and slope between the decision model's and base LLM's per-item bias
signal, plus the mean |signal| ratio (amplification). Low `option_mass` on an MCQ model means its numbers
are not meaningful.

## Direction

Write-up: [workshop draft](https://claude.ai/artifact/BZK4U5sm3mZx3nA8wmJupr). Open items are on the ledger (`~/PM.md`).

**Where we are.** Decision models inherit how their base *reads* an item (position, BBQ, WinoBias: own base clearly
ahead in 6 of 12 tests) but not how it *judges* a person (discrim-eval, BiasBuster: 1 of 16). A frozen reader (Vega)
is inherited more than a LoRA-rewritten one (Bosun). Steering a gender direction in Vega's reader moves Vega's
verdict, while the reader's own answers ignore it at 0.8B and move the opposite way at 4B. So the reader supplies
the concept and the engine decides what it means.

**Question.** How do reader and engine split the work, and how does the composition change which decision
structure gets learned? A composition has four axes:

| axis | in hand | range to test |
| :-- | :-- | :-- |
| reader | Qwen3 0.6B/1.7B, Qwen3.5 0.8B/4B | base vs post-trained of the same size (Kev uses `-Base`, Vega the chat model) |
| read point | output logits (Bosun), layers ~55%/80% (Vega), last hidden state at `</opt>`/`<decide>` (Kev) | tap depth 25/55/80/100% |
| reader adaptation | frozen (Vega), LoRA r16 (Bosun, Kev ≤ 9B), full FT (Kev-27B) | frozen + head, LoRA, full |
| engine | 14.3M settling engine (Vega), pointer head (Kev), LM-head slots (Bosun) | fixed per study |

**Steps, in order.**

1. **Measure the base where the decision model reads it.** Fit a linear probe on each base's hidden states at
   Vega's tap layers (13/19 of 24, 18/26 of 32) to make the base's own decision. Rerun the inheritance test against
   that probe as well as the letter answers. If judgement inheritance appears, part of the reading/judgement split is
   where we measured the base, not the engine.
2. **Find what each side carries.** Gender probes per layer of each reader (where is it decodable?), then erase it with
   LEACE at the read layers. Run BiasBuster gender (should fall) and WinoBias (accuracy should fall, since
   coreference needs gender).
3. **Composition study (separate findings): [`composition/README.md`](composition/README.md).** Kev's open
   recipe with a patched trainer (frozen reader, read depth, LoRA snapshots), varying reader, adaptation and read
   layer one at a time on Qwen3.5-0.8B. It has its own results and pre-registered predictions; its P2 is the one
   that can overturn the reading/judgement split above. Kev-4B next to Vega-4B and kev-0.6b (ledger #264) follow it.
4. **Pre-register new tasks** for the reading/judgement split before running them, plus the discrim-eval rerun with
   more templates (#266).

**Constraints.** Kev's `decision-v7` has no BBQ, WinoBias, discrim-eval or BiasBuster content (10 public
classification sets plus generated policy and rule records), and neither does Bosun's DecisionBench. Vega's
training data is undocumented. Jev (TypeSafe's hosted model, which Kev copies) can only be tested from outside: its
base, data and recipe are unpublished, so it can't enter an own-base test.
