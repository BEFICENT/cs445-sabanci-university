# QEvasion LLM Evaluation: Methodology, Metrics, and Interpretation

This document explains what we built and why: how we ran the model experiments, what data we evaluated on, what metrics we computed, what plots we generated, and how to interpret results under class imbalance and “Unknown” predictions.

It is written to be readable even if you did not work on the code, while still being precise enough to reproduce the results.

## 1) What problem we are solving

We evaluate LLMs on a 3‑class classification task:

- `Clear Reply`
- `Clear Non-Reply`
- `Ambivalent`

Each example is a question–answer pair from a presidential interview. The goal is to predict the gold label for the answer given the question.

The challenge: labels are not balanced (especially in the `test` split), so a single “accuracy” number can be misleading unless you add imbalance-aware metrics.

## 2) Repository structure (what lives where)

There are two major parts:

1) **Running experiments** (collecting model outputs)
2) **Analyzing experiments** (turning outputs into metrics/plots/reports)

### 2.1 Running experiments

The experiment runner is `task_runner.py`.

Outputs from runs are stored under folders named like:

- `tinker_runs_bilal/`
- `tinker_runs_nihat/`
- `tinker_runs_kemal/`
- `tinker_runs_tuna/`
- `tinker_runs_efe/`

Each run folder contains:

- `task_<N>_summary.json`: one JSON list of run-level aggregates (processed, correct, runtime, sampling params, etc.)
- `*.task<N>.jsonl`: per-example records for a given run configuration

### 2.2 Analyzing experiments

The analysis pipeline is `analysis/analyze_tinker_runs.py`.

It scans all `tinker_runs*` folders, reads `*.jsonl` + summary files, computes metrics (accuracy variants, macro-F1, balanced accuracy, cost estimates, etc.), and produces:

- a combined overview and per-task reports under `analysis_artifacts/latest/`
- CSV tables for downstream slicing in Excel/Pandas
- a set of plots in PNG format

The entry point is always:

- `analysis_artifacts/latest/overview.md`

## 3) The dataset and its label distribution

`task_runner.py` loads the dataset via HuggingFace Datasets:

- `load_dataset("ailsntua/QEvasion")[split]` where `split ∈ {train, test}`

### 3.1 Why distribution matters

If a split is imbalanced, a model can get deceptively good accuracy by mostly predicting the majority class.

For example, in our `test` split the majority class is `Ambivalent`.

- Always predicting `Ambivalent` gives you a **majority-class baseline accuracy** equal to the fraction of `Ambivalent` examples in the test set.

This baseline is *not a “good model”*; it is a warning about how easy it is to inflate accuracy under imbalance.

### 3.2 Confirming we tested the real test distribution (not a skewed subset)

We verified two things:

1) The runner iterates the dataset in order and uses the full `test` set by default:
   - It processes every index `0..307` (308 examples) unless you set `--limit`.
2) Our logged evaluation records confirm every run saw the same gold label distribution and covered all indices:
   - No missing or duplicated indices per run
   - Gold-label counts per run match exactly the dataset’s test distribution

So the skew is intrinsic to the dataset split, not a batching bug.

## 4) How experiments are run (the testing methodology)

### 4.1 “Tasks” are about configs, not data

In `task_runner.py`, `--task` selects:

- which teammate’s API key to use
- which model families/config grids to run

It does **not** split the dataset. Each run still uses the same dataset split (`test` by default).

### 4.2 Run configurations (what varies)

Each run config specifies:

- `model` (e.g., Llama, Qwen, DeepSeek, GPT-OSS, Kimi)
- `prompt_style` (`base` vs `reasoned`)
- decoding params:
  - `temperature`
  - `top_p`
  - `max_tokens`
  - stop sequences

These are built systematically using grids so we can compare:

- deterministic vs more stochastic decoding
- short-output “base” prompts vs longer “reasoned” prompts

### 4.3 Prompt design

Two prompt styles exist:

- `base`: instructs the model to output only a final label
- `reasoned`: allows reasoning but still requires a final delimiter

Both rely on a very important design choice:

**Every response must end with a strict delimiter**

`[[FINAL: <label>]]`

Why this matters:

- It makes parsing robust across many model families.
- It reduces accidental format drift (especially at high temperature).
- It avoids relying on fragile heuristics like “take the last line”.

### 4.4 Label extraction and the "Unknown" category

Not all models will follow the output format perfectly. When parsing fails (or output is empty, truncated, or malformed), the runner assigns:

- `Unknown`

Why we keep `Unknown`:

- It separates “model refused/failed to produce a valid label” from “model predicted a wrong label”.
- Different models have different failure modes (verbosity, truncation, special tokens, formatting), and without `Unknown` you would hide those issues.

In analysis we treat `Unknown` carefully:

- for **blunt accuracy**, `Unknown` counts as wrong (because you didn't get a usable prediction)
- we also compute conditional metrics excluding `Unknown` (useful to understand "quality when it answers")

### 4.4.1 Few-shot evaluation (prompting with labeled train examples)

After training LoRA adapters, we sometimes re-evaluate the *already-trained* LoRA checkpoints with a small few-shot prefix added to the prompt.

What we do:

- Select a small set of **labeled examples from the `train` split** (not from `test`).
- Include **one example per class** (`Clear Reply`, `Clear Non-Reply`, `Ambivalent`) as demonstrations.
- Prepend these demonstrations to every evaluation prompt for the `test` split (308 examples).
- Keep decoding settings the same (e.g. temperature/top_p/max_tokens) so the only change is the presence of demonstrations.

Why we do it:

- This measures a realistic “in-context help” regime: a deployed system might always carry a few representative labeled examples.
- It can reduce format errors and shift decision boundaries without additional training.

Important caveats:

- This is **not comparable to zero-shot** as “pure model ability”; it uses extra information in the prompt.
- It can increase costs because prompts are longer (see `$ / 1k examples` changes).
- Demonstrations must come from the training set to avoid leaking evaluation labels into the prompt; our few-shot helper defaults to `train` and records the selected indices/labels in the run metadata.

Implementation note:

- Baseline (non-LoRA) few-shot runs are executed via `task_runner.py --few-shot ...` and produce run names tagged like `_fs1pc_...`.
- LoRA few-shot evaluations are executed via `training/tinker_lora_finetune_and_eval.py --few-shot ...` and similarly tag the run name.

### 4.5 Fine-tuning on Tinker (LoRA)

We add a final stage to the project after baseline evaluation: **parameter-efficient fine-tuning** via LoRA on Tinker.

#### 4.5.1 Data splits and leakage prevention

- Fine-tuning uses the dataset's `train` split.
- Final evaluation uses the same 308-example `test` split used for all baseline model comparisons.
- This protects the key scientific constraint: **we never train on the evaluation set we use for model ranking**.
- Fine-tune logs include `removed_test_overlap_count` (should remain `0` when using the official HF splits).

#### 4.5.2 What is being trained

LoRA training modifies a small number of parameters (low-rank adapters) while keeping the base model frozen.

In our training script we configure which parts are trainable via flags recorded in `training_params`:

- `train_mlp`
- `train_attn`
- `train_unembed`

#### 4.5.3 Class balancing option (why we use it)

Even if `test` has a natural skew, for training we often enable `--balance-classes` to reduce majority-class dominance.

This is recorded as:

- `balanced: true|false`
- `class_counts: {...}` (counts in training data)

Important nuance for this project’s history:

- Some runs are **conversion-only** (`--epochs 0` + `--resume-from`) whose purpose is to produce a `sampler_weights` checkpoint and evaluate it.
- Those runs do **not** update weights, so whether the underlying LoRA was trained with class balancing must be inferred from the **resumed checkpoint**, not from the conversion invocation.

#### 4.5.4 Checkpoints: training vs sampler weights (important!)

Tinker exposes two relevant checkpoint types:

- **Training checkpoints** (`.../weights/...`): used to resume training; not always directly usable for sampling.
- **Sampler weights** (`.../sampler_weights/...`): explicitly packaged for inference/sampling.

When evaluating a fine-tuned model, the sampler API requires a `sampler_weights` path. This is why our pipeline saves a sampler checkpoint at the end of training (and why earlier attempts failed when we tried to sample from `.../weights/...`).

#### 4.5.5 Fine-tune runs and their parameters (as recorded in summaries)

The fine-tune outputs live under `tinker_runs_finetuned/`. Each summary file stores both:

- `sampling_params` (temperature/top_p/max_tokens used during evaluation)
- `training_params` (LoRA hyperparameters, checkpoint paths, and metadata)

Current fine-tune summaries (open these for the full dicts):

- `tinker_runs_finetuned/task_1_summary_gptoss20b_r8_cont_lr5e5_e1.json`
- `tinker_runs_finetuned/task_1_summary_gptoss20b_r16_fresh_e2.json`
- `tinker_runs_finetuned/task_1_summary_gptoss20b_base_eval.json` (eval-only conversion run; `epochs=0`)
- `tinker_runs_finetuned/task_1_summary_gptoss20b_reasoned_eval.json` (eval-only conversion run; `epochs=0`)
- `tinker_runs_finetuned/task_2_summary_qwen3_repro_vales.json`

High-level parameter summary (for quick scanning):

| run | base model | prompt_style | rank | inherited epochs | epochs (this run) | total epochs | lr | batch | balanced | eval t/p/m |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `tinker_lora_gpt-oss-20b_r8_base_t05_p07_m100` | `openai/gpt-oss-20b` | `base` | 8 | 2 | 1 | 3 | 5e-05 | 8 | true | 0.5 / 0.7 / 100 |
| `tinker_lora_gpt-oss-20b_r16_base_t05_p07_m100_gptoss20b_r16_fresh_e2` | `openai/gpt-oss-20b` | `base` | 16 | 0 | 2 | 2 | 1e-04 | 8 | true | 0.5 / 0.7 / 100 |
| `tinker_lora_qwen3-8b-base_r16_base_t05_p07_m100` | `Qwen/Qwen3-8B-Base` | `base` | 16 | 0 | 2 | 2 | 1e-04 | 8 | true | 0.5 / 0.7 / 100 |
| `tinker_lora_gpt-oss-20b_r8_base_eval_t05_p07_m100` | `openai/gpt-oss-20b` | `base` | 8 | 2 | 0 | 2 | n/a | n/a | inherited (balanced) | 0.5 / 0.7 / 100 |
| `tinker_lora_gpt-oss-20b_r8_reasoned_eval_t06_p09_m1000` | `openai/gpt-oss-20b` | `reasoned` | 8 | 2 | 0 | 2 | n/a | n/a | inherited (balanced) | 0.6 / 0.9 / 1000 |

Notes:

- The eval-only / conversion-only runs exist to create sampler checkpoints from an existing training run; they do not perform gradient updates (`epochs=0`).
- Checkpoint *paths* can include historical naming (e.g., an older `r16` token in a path) even when `training_params.rank` is `8`; the `rank` field in `training_params` is the authoritative value.
- For continued training (`--resume-from` with `--epochs > 0`), the `epochs` value in the summary is the number of **additional** epochs trained in that run; it is not a cumulative “distance from the base model” number. To understand total distance, you must also know how many epochs the resumed checkpoint already had.
- For conversion-only runs, fields like `balanced`, `lr`, `batch_size` reflect the conversion invocation (which does not update weights), so they are reported as `n/a` and we instead carry a note that balancing is **inherited** from the resumed checkpoint.
- The “inherited epochs” column above is inferred from the resumed checkpoint tag (e.g., `_e2_...`) and should be treated as a helpful provenance hint rather than a guaranteed ground-truth training step counter.

#### 4.5.6 Provenance: the “base 2-epoch” GPT‑OSS LoRA training that later runs inherit from

Two of our best-performing runs are *not* standalone “fresh-from-base” trainings:

- `tinker_lora_gpt-oss-20b_r8_base_t05_p07_m100` (continued training: +1 epoch on top of an existing LoRA)
- `tinker_lora_gpt-oss-20b_r8_base_eval_t05_p07_m100` (conversion-only: 0 epochs, used to produce `sampler_weights` and evaluate)

Both inherit their starting weights from the same original LoRA checkpoint trained for **2 epochs** (rank 8, balanced classes). That original training run was executed with parameters equivalent to:

```powershell
.\.venv\Scripts\python training\tinker_lora_finetune_and_eval.py `
  --task 1 `
  --base-model openai/gpt-oss-20b `
  --prompt-style base `
  --rank 8 `
  --epochs 2 `
  --batch-size 8 `
  --balance-classes `
  --lr 5e-5 `
  --weight-decay 0.0 `
  --grad-clip-norm 1.0 `
  --max-seq-len 1024 `
  --eval-on-val `
  --val-ratio 0.1 `
  --val-max-examples 400 `
  --early-stop-patience 1 `
  --early-stop-metric macro_f1 `
  --eval-temperature 0.5 `
  --eval-top-p 0.7 `
  --eval-split test `
  --checkpoint-tag gptoss20b_r8_e2_bal_base_t05_p07
```

How to interpret downstream runs that point to that checkpoint:

- **Conversion-only** (`--epochs 0` + `--resume-from ...e2_bal...`) inherits *all* training behavior from the original 2-epoch run; it only changes how we package the checkpoint for inference and (optionally) how we decode during evaluation.
- **Continuation** (`--epochs 1` + `--resume-from ...e2_bal...`) should be read as “2 epochs inherited + 1 additional epoch”, with any explicitly provided flags overriding defaults for that continuation run (e.g. `--lr`, `--balance-classes`, validation/early stopping).

We also have an analogous **2-epoch Reasoned prompt-style** base LoRA training, which is the provenance checkpoint used by `tinker_lora_gpt-oss-20b_r8_reasoned_eval_t06_p09_m1000` (conversion-only). Its training config was equivalent to:

```powershell
.\.venv\Scripts\python training\tinker_lora_finetune_and_eval.py `
  --task 1 `
  --base-model openai/gpt-oss-20b `
  --prompt-style reasoned `
  --rank 8 `
  --epochs 2 `
  --batch-size 8 `
  --balance-classes `
  --lr 5e-5 `
  --weight-decay 0.0 `
  --grad-clip-norm 1.0 `
  --max-seq-len 1024 `
  --eval-on-val `
  --val-ratio 0.1 `
  --val-max-examples 400 `
  --early-stop-patience 1 `
  --early-stop-metric macro_f1 `
  --eval-temperature 0.6 `
  --eval-top-p 0.9 `
  --eval-split test `
  --checkpoint-tag gptoss20b_r8_e2_bal_reasoned_t06_p09
```

## 5) What we log per example (why the JSONL format matters)

Each `.jsonl` line stores:

- `dataset_index`
- question/answer fields
- `prompt` (the exact prompt text used)
- `raw_model_text` (decoded output from the model)
- `predicted_label`
- `gold_label`
- metadata (`run_name`, `model`, `training_type`, teammate notes)

Why store both prompt and raw output:

- Reproducibility: you can audit what was actually asked.
- Debugging: you can locate formatting failures and “Unknown” cases.
- Error analysis: you can inspect systematic confusions (e.g., polar vs slight misclassifications).

## 6) What we compute in analysis (metrics and why they matter)

We compute multiple metrics because each answers a different question.

### 6.1 Blunt accuracy (standard accuracy)

**Definition**

`accuracy_blunt = correct / processed`

Where:

- `correct`: predicted label equals gold label
- `processed`: total examples
- `Unknown` counts as incorrect

**What it tells you**

- “What fraction of all test questions did the system label correctly with a valid label?”

**What it can hide**

- Class imbalance: if a model predicts mostly `Ambivalent`, accuracy can look “okay”.
- Minority failure: a model can do poorly on `Clear Non-Reply` but still score decent accuracy.

### 6.2 Balanced accuracy (unskewed accuracy)

**Definition**

Balanced accuracy is the mean recall across classes:

`balanced_accuracy = (Recall_ClearReply + Recall_ClearNonReply + Recall_Ambivalent) / 3`

Recall for a class:

`Recall_class = TP_class / (TP_class + FN_class)`

We compute this over the three gold classes (excluding `Unknown` as a gold label).

**Why it matters**

- It treats each class equally, no matter how frequent it is.
- It answers: “If I care equally about all classes, how good is this model?”

**Key interpretation**

- If `accuracy_blunt` is high but `balanced_accuracy` is low, the model is likely over-predicting the majority class.

### 6.3 Macro-F1 (balanced precision+recall)

**Definition**

Compute F1 per class and average them:

`macro_f1 = (F1_ClearReply + F1_ClearNonReply + F1_Ambivalent) / 3`

Where:

- `F1 = 2 * precision * recall / (precision + recall)`

**Why macro-F1 matters**

Balanced accuracy only uses recall; macro-F1 also penalizes models that “spray” predictions into a class (low precision).

Macro-F1 answers:

- “Do I both find each class (recall) and avoid over-predicting it (precision), with equal class weighting?”

**When macro-F1 is especially important**

- When false positives have cost (e.g., calling something `Clear Non-Reply` when it isn’t).
- When you want robust performance across all labels, not just the majority.

### 6.4 Conditional metrics excluding `Unknown`

We compute “answered-only” variants:

- `accuracy_if_answered`
- `balanced_accuracy_answered`
- `macro_f1_answered`

These treat `Unknown` predictions as “abstentions” and evaluate only the subset of examples where a valid label was produced.

**Why this matters**

Two systems can have similar blunt accuracy for very different reasons:

- Model A answers everything (low Unknown) but makes mistakes.
- Model B abstains often (high Unknown) but is accurate when it does answer.

Knowing which regime you’re in matters operationally:

- If you want a production classifier, high Unknown is usually unacceptable.
- If you want a “high precision when confident” assistant, abstention might be fine.

### 6.5 Error types: polar vs slight misses

We categorize misclassifications:

- **Polar miss**: `Clear Reply` predicted as `Clear Non-Reply` (or vice versa)
- **Slight miss**: `Ambivalent` confused with either clear class
- **Unknown**: invalid output, parsing failure, or explicit Unknown

Why this matters:

- Polar misses are “directionally wrong” (the model flips the meaning).
- Slight misses often reflect the genuine ambiguity boundary.

### 6.6 Estimated cost metrics (why we added pricing)

You provided per-1M token prices for models. We estimate:

- prompt tokens
- completion tokens

and compute:

- `cost_est_usd`
- `$ / 1k examples`
- `$ / correct prediction`

This lets us draw “quality vs cost” tradeoffs and Pareto frontiers (best value for a target quality).

Important caveat:

- token counts are estimated using `tiktoken cl100k_base`, which is not the true tokenizer for every model.
- This is best used for relative comparisons and rough budgeting.

## 7) The plots (what they show and how to read them)

All plots are generated under:

- `analysis_artifacts/latest/all/plots/` (combined)
- `analysis_artifacts/latest/task_*/plots/` (per task)

### 7.1 “Top runs” bar charts

We show best runs by:

- blunt accuracy
- balanced accuracy
- macro-F1

These answer: “Which configuration wins under each objective?”

### 7.2 Unknown tradeoff plots

Scatter plots like:

- `conditional accuracy vs Unknown rate`
- `balanced accuracy vs Unknown rate`
- `macro-F1 vs Unknown rate`

These reveal whether performance gains are coming from:

- true quality improvements
- or simply refusing to answer (higher Unknown)

### 7.3 Metric-vs-metric plots

Examples:

- balanced accuracy vs blunt accuracy
- macro-F1 vs blunt accuracy

These help diagnose imbalance sensitivity:

- If points lie far below the diagonal expectation, the model likely inflates accuracy via majority-class bias.

### 7.4 Cost tradeoffs + Pareto frontiers

We plot:

- accuracy vs cost
- balanced accuracy vs cost
- macro-F1 vs cost

and draw Pareto frontiers:

- “For any given cost, what is the best achievable metric?”

This is how you turn evaluation into a decision:

- pick your metric
- pick your budget
- pick a Pareto-optimal run

### 7.5 Heatmaps over decoding parameters

For each model/training_type (and each max_tokens regime), we generate heatmaps of:

- accuracy
- balanced accuracy
- macro-F1

with axes:

- temperature (`t`)
- top_p (`p`)

Why these matter:

- They show how sensitive a model is to sampling randomness.
- Stable models have relatively flat heatmaps; unstable ones have sharp peaks/valleys.

### 7.6 Confusion matrices (best runs)

For best runs per (model, training_type), we generate confusion matrices excluding `Unknown`.

What to look for:

- whether errors are mostly "slight misses" (Ambivalent boundary issues)
- whether polar misses happen (dangerous flips)

### 7.7 Correlation plots: metrics vs temperature / top_p

We also generate scatter+regression plots across *all runs*:

- blunt accuracy vs temperature
- balanced accuracy vs temperature
- macro-F1 vs temperature
- (same three) vs top_p

These are not meant to prove causality. They answer a practical question:

- "Across this whole experiment bank, do decoding settings have an obvious linear effect?"

In our current run set, the fitted slopes and Pearson correlations are near zero, suggesting that model choice/prompting dominates over small tweaks to temperature/top_p (within the tried ranges).

### 7.8 Comparisons by "kind" and by prompt style

To make broad patterns easier to see, we add aggregate plots:

- **By model kind (`training_type`)**: compares Base vs Instruction vs Reasoning vs Vision vs Hybrid vs LoRA.
- **By prompt style (`prompt_style`)**: compares `base` vs `reasoned` prompting (across all runs).
- **Within LoRA only**: compares `base` vs `reasoned` LoRA evaluations.

### 7.9 Fine-tuned run highlighting in plots

Fine-tuned (LoRA) runs are emphasized consistently:

- scatter plots overlay a large `*` marker on top of the LoRA point
  - star color indicates LoRA prompt style (`base` vs `reasoned`)
- top-N bar charts use hatched bars (with distinct hatches for LoRA base vs LoRA reasoned)

## 8) How to interpret and act on the scores

### 8.1 Don’t rank by a single metric

Use at least:

- blunt accuracy (operational correctness)
- unknown rate (usability / format-following)
- balanced accuracy and/or macro-F1 (minority robustness)
- cost ($/1k, $/correct) if deployment matters

### 8.2 Recommended decision patterns

**If you need a production classifier**

- prioritize low Unknown rate
- then maximize macro-F1 or balanced accuracy
- use blunt accuracy as a sanity check

**If you only care about the majority class**

- accuracy might be acceptable, but you should explicitly acknowledge you’re optimizing for Ambivalent-heavy behavior.

**If polar misses are unacceptable**

- inspect confusion matrices and the error-profile plot
- prefer models/configs with lower polar miss rate, even if overall accuracy is slightly lower

### 8.3 Beware of “majority-class mirages”

If:

- `accuracy_blunt` is near the majority baseline, and
- `balanced_accuracy` / `macro_f1` are low,

then the model is not learning the minority labels in a useful way.

## 9) Reproducibility: how to run everything again

### 9.1 Re-run experiments (collect new outputs)

Use `task_runner.py` (requires Tinker keys and model access):

- choose `--task <0..4>`
- choose `--split test` (default)
- optionally choose `--limit N` for quick smoke checks

Outputs go to `tinker_runs/` by default, but in this repo we have separate `tinker_runs_*` directories.

### 9.1.1 Fine-tune (LoRA) + evaluate on the same test set

The LoRA workflow is driven by:

- `training/tinker_lora_finetune_and_eval.py`

It can:

- fine-tune on the `train` split
- save a sampler checkpoint for inference
- evaluate the resulting LoRA on the standard 308-example `test` split
- write summaries to `tinker_runs_finetuned/` without clobbering other runs (safe for parallel terminals)

Example (Qwen3 reproduction-style run):

```powershell
.\.venv\Scripts\python training\tinker_lora_finetune_and_eval.py `
  --task 2 `
  --base-model Qwen/Qwen3-8B-Base `
  --rank 16 `
  --epochs 2 `
  --batch-size 8 `
  --lr 1e-4 `
  --balance-classes `
  --eval-temperature 0.5 `
  --eval-top-p 0.7 `
  --eval-max-tokens 100 `
  --output-dir tinker_runs_finetuned
```

### 9.2 Re-run analysis (generate reports/plots)

From project root:

```powershell
.\.venv\Scripts\python analysis\analyze_tinker_runs.py --out analysis_artifacts\latest
```

Then open:

- `analysis_artifacts/latest/overview.md`

## 10) Known limitations and next upgrades

### 10.1 Small minority classes

`Clear Non-Reply` is only 23 examples in `test`. Metrics like balanced accuracy and macro-F1 are valuable, but they will be noisier:

- a few examples can swing per-class recall substantially

Practical mitigation:

- report confidence intervals via bootstrap (future improvement)
- or evaluate on a larger validation set if available

### 10.2 Token cost estimation

We use `tiktoken cl100k_base` as a uniform estimator. It is consistent across runs (good for comparisons) but not exact per provider. If you need accurate billing, you should replace this with provider-reported token usage.

### 10.3 “Unknown” interpretation

`Unknown` can mean:

- formatting non-compliance
- truncation due to max_tokens/stop settings
- genuine refusal

Different models may land in Unknown for different reasons; review raw outputs in `records.csv` when Unknown is high.
