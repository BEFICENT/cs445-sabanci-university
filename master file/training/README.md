# Fine-tuning a small model (LoRA) and re-testing

This repo uses **Tinker** for inference (`task_runner.py`) and can also do **LoRA fine-tuning on Tinker** using the installed `tinker` training client.

## Recommended base model + baseline config

From our evals (`analysis_artifacts/latest/all/tables/runs.csv`), the best Qwen-8B-Base config is:

- model: `Qwen/Qwen3-8B-Base`
- decoding: `temperature=0.5`, `top_p=0.7`, `max_tokens=100`
- run id (baseline): `kemal_qwen3_8b_base_base_t05_p07_m100`

## Option A (preferred): Train + test entirely on Tinker

This avoids local GPU requirements. It uses:

- `tinker.ServiceClient().create_lora_training_client(...)` for training
- `training_client.save_weights_and_get_sampling_client()` for inference on the trained weights

Run (ensure `TINKER_API_KEY` is set, or reuse the same env-var scheme you use for `task_runner.py`):

```powershell
.\.venv\Scripts\python training\tinker_lora_finetune_and_eval.py `
  --base-model Qwen/Qwen3-8B-Base `
  --rank 16 `
  --epochs 1 `
  --batch-size 8 `
  --lr 1e-4 `
  --balance-classes `
  --eval-on-val `
  --early-stop-patience 1 `
  --eval-split test `
  --eval-temperature 0.5 `
  --eval-top-p 0.7 `
  --eval-max-tokens 100 `
  --output-dir tinker_runs_finetuned
```

If you see a Tinker error like `Could not convert loss function inputs to array record`, reduce raggedness:
- The script pads the full `(prompt+label)` sequence within each batch and supplies per-token `target_tokens` and a `weights` mask so only the label suffix contributes to loss.
- If it still happens, set `--batch-size 1` (some backends are stricter about batching variable-length data).

Practical guidance on epochs:
- Start with `--epochs 1` to validate the pipeline and get a first improvement.
- Then try `--epochs 2` (or enable `--eval-on-val --early-stop-patience 1`) to avoid overfitting.
- The dataset is small (~3.4k train), so LoRA can overfit quickly; use validation/early stopping when possible.

Then regenerate analysis:

```powershell
.\.venv\Scripts\python analysis\analyze_tinker_runs.py --out analysis_artifacts\latest
```

Leakage note:
- The scripts train only on the HF `train` split and evaluate on the same 308 `test` samples as before.
- As an extra safeguard, `training/tinker_lora_finetune_and_eval.py` drops any train rows that would overlap with `test` by `(question, interview_answer)` (it should be 0; logged as `removed_test_overlap_count`).

## Option B: Train locally (GPU) and then test on Tinker

## Install (on the training machine)

```powershell
.\.venv\Scripts\python -m pip install -r training\requirements-train.txt
```

## Train LoRA

Example (edit output path and batch settings to match your GPU):

```powershell
.\.venv\Scripts\python training\train_lora_qevasion.py `
  --base-model Qwen/Qwen3-8B-Base `
  --out-dir training_outputs\qwen3_8b_lora `
  --epochs 2 `
  --lr 1e-4 `
  --max-seq-len 1024 `
  --per-device-train-batch 1 `
  --grad-accum 16 `
  --balance-classes
```

This produces a LoRA adapter in `training_outputs/qwen3_8b_lora/adapter/`.

## Merge LoRA (to create a single deployable model directory)

```powershell
.\.venv\Scripts\python training\merge_lora.py `
  --base-model Qwen/Qwen3-8B-Base `
  --adapter-dir training_outputs\qwen3_8b_lora\adapter `
  --out-dir training_outputs\qwen3_8b_lora\merged
```

## Upload merged model to HuggingFace (so Tinker can load it)

From the training machine (logged in with `huggingface-cli login`):

```powershell
huggingface-cli upload <your-username>/qwen3-8b-qevasion-lora training_outputs\qwen3_8b_lora\merged --repo-type model
```

## Re-test via Tinker using `task_runner.py`

Set your model env var to the **fine-tuned model id** and re-run just the chosen config:

```powershell
$env:MODEL_KEMAL_QWEN3_8B_BASE = "<your-username>/qwen3-8b-qevasion-lora"
.\.venv\Scripts\python task_runner.py --task 2 --split test --run-ids kemal_qwen3_8b_base_base_t05_p07_m100 --output-dir tinker_runs_finetuned
```

Then regenerate analysis:

```powershell
.\.venv\Scripts\python analysis\analyze_tinker_runs.py --out analysis_artifacts\latest
```
