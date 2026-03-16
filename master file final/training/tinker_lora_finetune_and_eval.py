from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tinker
from datasets import load_dataset
from tinker import types
from transformers import AutoTokenizer

# Ensure repo root is on sys.path so we can import `task_runner.py` when this file is executed directly.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Reuse the exact parsing + prompt templates used for baseline evaluation.
from task_runner import build_prompt, configure_api, normalize_label  # noqa: E402


ALLOWED_LABELS = ("Clear Reply", "Clear Non-Reply", "Ambivalent")


def _get_question_answer_label(sample: dict[str, Any]) -> tuple[str, str, str]:
    question = str(sample.get("question") or "")
    answer = str(sample.get("interview_answer") or sample.get("answer") or "")
    gold = _example_label(sample)
    return question, answer, gold


def _few_shot_completion_text(*, label: str, prompt_style: str) -> str:
    if prompt_style == "reasoned":
        return f"[[FINAL: {label}]]"
    return f" {label}]]"


def _select_few_shot_examples(
    tokenizer,
    *,
    split: str,
    per_class: int,
    seed: int,
    strategy: str,
    prompt_style: str,
) -> list[dict[str, Any]]:
    ds = load_dataset("ailsntua/QEvasion")[split]
    rng = random.Random(int(seed))

    by_label: dict[str, list[int]] = {lbl: [] for lbl in ALLOWED_LABELS}
    for i in range(len(ds)):
        _, _, gold = _get_question_answer_label(ds[int(i)])
        if gold in by_label:
            by_label[gold].append(int(i))

    chosen: list[dict[str, Any]] = []
    for lbl in ALLOWED_LABELS:
        idxs = by_label.get(lbl, [])
        if not idxs:
            continue

        if strategy == "random":
            rng.shuffle(idxs)
            pick = idxs[: int(per_class)]
        else:
            # Prefer short examples to reduce prompt bloat (measured by prompt token length).
            scored: list[tuple[int, int]] = []
            for idx in idxs:
                q, a, _ = _get_question_answer_label(ds[int(idx)])
                demo = build_prompt(q, a, prompt_style) + _few_shot_completion_text(
                    label=lbl, prompt_style=prompt_style
                )
                tok_len = len(tokenizer.encode(demo, add_special_tokens=True))
                scored.append((tok_len, int(idx)))
            scored.sort(key=lambda x: (x[0], x[1]))
            pick = [idx for _, idx in scored[: int(per_class)]]

        for idx in pick:
            q, a, _ = _get_question_answer_label(ds[int(idx)])
            prompt_text = build_prompt(q, a, prompt_style)
            prompt_tokens = len(tokenizer.encode(prompt_text, add_special_tokens=True))
            chosen.append(
                {
                    "dataset_index": int(idx),
                    "gold_label": lbl,
                    "question": q,
                    "answer": a,
                    "prompt_tokens": int(prompt_tokens),
                }
            )

    chosen.sort(
        key=lambda d: (ALLOWED_LABELS.index(d["gold_label"]), d["prompt_tokens"], d["dataset_index"])
    )
    return chosen


@dataclass(frozen=True)
class TrainParams:
    base_model: str
    rank: int
    seed: int
    train_mlp: bool
    train_attn: bool
    train_unembed: bool
    learning_rate: float
    weight_decay: float
    grad_clip_norm: float
    epochs: float
    batch_size: int
    balance_classes: bool
    max_train_examples: int | None
    max_seq_len: int


@dataclass(frozen=True)
class EvalParams:
    split: str
    max_tokens: int
    temperature: float
    top_p: float
    stop: list[str]

@dataclass(frozen=True)
class ValParams:
    enabled: bool
    ratio: float
    max_examples: int | None
    early_stop_patience: int
    early_stop_metric: str


def _example_label(ex: dict[str, Any]) -> str:
    lbl = ex.get("clarity_label") or ex.get("label") or ""
    return str(lbl)

def _norm_text(s: str) -> str:
    return " ".join((s or "").split())

def _drop_any_train_rows_overlapping_test(ds_train) -> tuple[Any, int]:
    """
    Safety guard: ensure we never train on examples that appear in the `test` split.

    This *should* already be true because QEvasion provides disjoint splits, but we enforce it anyway.
    Matching is done on normalized (question, interview_answer).
    """
    ds_test = load_dataset("ailsntua/QEvasion")["test"]
    test_fps = {
        (_norm_text(ex.get("question") or ""), _norm_text(ex.get("interview_answer") or ""))
        for ex in ds_test
    }

    keep = []
    removed = 0
    for i in range(len(ds_train)):
        ex = ds_train[int(i)]
        fp = (_norm_text(ex.get("question") or ""), _norm_text(ex.get("interview_answer") or ""))
        if fp in test_fps:
            removed += 1
            continue
        keep.append(i)
    return ds_train.select(keep), removed


def _acquire_lock(lock_path: Path, *, timeout_sec: float = 60.0, poll_sec: float = 0.2) -> int | None:
    """
    Cross-process lock via exclusive file creation.

    Returns an OS-level file descriptor while the lock is held, or None if timed out.
    """
    deadline = time.time() + float(timeout_sec)
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
    while True:
        try:
            return os.open(str(lock_path), flags)
        except FileExistsError:
            if time.time() >= deadline:
                return None
            time.sleep(float(poll_sec))


def _release_lock(lock_path: Path, fd: int | None) -> None:
    if fd is None:
        return
    try:
        os.close(fd)
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except Exception:
            # Best-effort cleanup; a stale lock file can be manually deleted.
            pass


def _make_datum(
    tokenizer,
    question: str,
    answer: str,
    gold_label: str,
    *,
    prompt_style: str = "base",
) -> types.Datum:
    prompt_text = build_prompt(question, answer, prompt_style)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    # For `base`, the prompt ends at `[[FINAL:` and we train the continuation to be ` <label>]]`.
    # For `reasoned`, we train the model to emit a valid final marker directly.
    if prompt_style == "reasoned":
        label_text = f" [[FINAL: {gold_label}]]"
    else:
        label_text = f" {gold_label}]]"
    label_ids = tokenizer.encode(label_text, add_special_tokens=False)
    return _make_datum_from_ids(tokenizer, prompt_ids=prompt_ids, label_ids=label_ids)


def _make_datum_from_ids(
    tokenizer,
    *,
    prompt_ids: list[int],
    label_ids: list[int],
    max_seq_len: int | None = None,
    pad_to: int | None = None,
) -> types.Datum:
    """
    Create a training Datum.

    Important: many backends cannot batch ragged tensors in `loss_fn_inputs`.
    Tinker expects `target_tokens` and `weights` to be per-token and match the input
    token_count. We train a next-token objective on the full (prompt + label) sequence,
    and mask loss so only the label suffix contributes.
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    # Build the full sequence the model consumes.
    full_ids = list(prompt_ids) + list(label_ids)
    if max_seq_len is not None and len(full_ids) > max_seq_len:
        # Keep the *end* of the prompt so the label region stays intact.
        # We must preserve at least (len(label_ids) + 1) tokens so the first label token
        # has a preceding context position to be predicted from.
        min_keep = max(len(label_ids) + 1, 8)
        keep = max(min_keep, max_seq_len)
        full_ids = full_ids[-keep:]

    token_count = len(full_ids)

    # Next-token targets (same length as input sequence).
    target_tokens = full_ids[1:] + [int(pad_id)]

    # Loss mask: only positions that predict label tokens should contribute.
    # If label starts at original prompt boundary, the first label token is predicted at position (prompt_len - 1).
    # After truncation, we approximate by masking the last `len(label_ids)` prediction positions.
    weights = [0.0] * token_count
    start = max(0, token_count - len(label_ids) - 1)
    for i in range(start, token_count - 1):
        weights[i] = 1.0

    if pad_to is not None and token_count < pad_to:
        full_ids = full_ids + [int(pad_id)] * (pad_to - token_count)
        target_tokens = target_tokens + [int(pad_id)] * (pad_to - token_count)
        weights = weights + [0.0] * (pad_to - token_count)

    return types.Datum(
        model_input=types.ModelInput.from_ints(full_ids),
        loss_fn_inputs={"target_tokens": target_tokens, "weights": weights},
    )


def _balanced_indices(labels: list[str], rng: random.Random) -> list[int]:
    by_label: dict[str, list[int]] = {lbl: [] for lbl in ALLOWED_LABELS}
    for i, lbl in enumerate(labels):
        if lbl in by_label:
            by_label[lbl].append(i)
    max_c = max((len(v) for v in by_label.values()), default=0)
    out: list[int] = []
    for lbl, idxs in by_label.items():
        if not idxs:
            continue
        reps = int(math.ceil(max_c / len(idxs)))
        out.extend(idxs * reps)
    rng.shuffle(out)
    return out


def _format_tp(temp: float, top_p: float, max_tokens: int) -> str:
    # Mirrors `task_runner.py` naming: f"{value}".replace(".", "") (tenths).
    t_tag = str(temp).replace(".", "")
    p_tag = str(top_p).replace(".", "")
    return f"t{t_tag}_p{p_tag}_m{max_tokens}"

def _compute_metrics(golds: list[str], preds: list[str]) -> dict[str, float]:
    assert len(golds) == len(preds)
    total = len(golds)
    correct = 0
    unknown = 0
    # confusion counts only for valid labels
    tp = {lbl: 0 for lbl in ALLOWED_LABELS}
    gold_counts = {lbl: 0 for lbl in ALLOWED_LABELS}
    pred_counts = {lbl: 0 for lbl in ALLOWED_LABELS}

    for g, p in zip(golds, preds):
        if p not in ALLOWED_LABELS:
            unknown += 1
        if p == g:
            correct += 1
        if g in ALLOWED_LABELS:
            gold_counts[g] += 1
        if p in ALLOWED_LABELS:
            pred_counts[p] += 1
        if g in ALLOWED_LABELS and p in ALLOWED_LABELS and g == p:
            tp[g] += 1

    acc = (correct / total) if total else 0.0
    unk_rate = (unknown / total) if total else 0.0

    recalls = []
    f1s = []
    for lbl in ALLOWED_LABELS:
        g = gold_counts[lbl]
        p = pred_counts[lbl]
        t = tp[lbl]
        recall = (t / g) if g else 0.0
        precision = (t / p) if p else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        recalls.append(recall)
        f1s.append(f1)

    bal_acc = sum(recalls) / len(recalls) if recalls else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return {
        "accuracy": acc,
        "unknown_rate": unk_rate,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "LoRA fine-tune a base model using Tinker TrainingClient, then evaluate via Tinker SamplingClient.\n"
            "This runs training on Tinker (not on your local GPU)."
        )
    )
    ap.add_argument(
        "--task",
        type=int,
        default=2,
        help=(
            "Task-runner teammate id used to select the Tinker API key (via configure_api) and name the summary file. "
            "This does not change which dataset split is used."
        ),
    )
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B-Base")
    ap.add_argument(
        "--prompt-style",
        default="base",
        choices=["base", "reasoned"],
        help="Prompt style to match `task_runner.py` (base=label-only, reasoned=reasoning allowed).",
    )
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-mlp", action="store_true", default=True)
    ap.add_argument("--no-train-mlp", dest="train_mlp", action="store_false")
    ap.add_argument("--train-attn", action="store_true", default=True)
    ap.add_argument("--no-train-attn", dest="train_attn", action="store_false")
    ap.add_argument("--train-unembed", action="store_true", default=True)
    ap.add_argument("--no-train-unembed", dest="train_unembed", action="store_false")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-clip-norm", type=float, default=1.0)
    ap.add_argument("--epochs", type=float, default=1.0, help="Number of passes over train split.")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=1024, help="Max tokens for (prompt+label) during training.")
    ap.add_argument("--balance-classes", action="store_true", help="Upsample to equalize class frequency.")
    ap.add_argument("--max-train-examples", type=int, default=None, help="Optional cap for quick experiments.")
    ap.add_argument("--save-state-name", default=None, help="Optional checkpoint name to persist weights in Tinker.")
    ap.add_argument(
        "--save-state-every-epoch",
        action="store_true",
        help="Save a Tinker checkpoint at each epoch boundary (useful for later resume).",
    )
    ap.add_argument(
        "--no-save-final",
        dest="save_final",
        action="store_false",
        default=True,
        help="Disable automatic final checkpoint save (by default, saves a reusable checkpoint when training completes).",
    )
    ap.add_argument(
        "--checkpoint-tag",
        default=None,
        help=(
            "Optional tag appended to checkpoint names to avoid collisions (default: timestamp+pid). "
            "Only affects checkpoint naming, not run_name."
        ),
    )
    ap.add_argument(
        "--resume-from",
        default=None,
        help="Resume LoRA training from a Tinker checkpoint path (restores optimizer state).",
    )

    ap.add_argument("--eval-on-val", action="store_true", help="Evaluate on a held-out validation set each epoch.")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio from train split.")
    ap.add_argument("--val-max-examples", type=int, default=400, help="Max validation examples per epoch eval.")
    ap.add_argument("--early-stop-patience", type=int, default=0, help="Stop if val metric doesn't improve for N epochs.")
    ap.add_argument(
        "--early-stop-metric",
        default="macro_f1",
        choices=["macro_f1", "balanced_accuracy", "accuracy"],
        help="Metric used for early stopping when --eval-on-val is set.",
    )

    ap.add_argument("--eval-split", default="test", choices=["train", "test"])
    ap.add_argument(
        "--eval-max-tokens",
        type=int,
        default=None,
        help="Max tokens for evaluation generation (default: 100 for base, 1000 for reasoned).",
    )
    ap.add_argument("--eval-temperature", type=float, default=0.5)
    ap.add_argument("--eval-top-p", type=float, default=0.7)
    ap.add_argument(
        "--eval-stop",
        default=None,
        help="Stop sequences separated by | (default matches task_runner: base=']]|\\n\\n', reasoned=']]|\\n\\n\\n').",
    )
    ap.add_argument(
        "--eval-from",
        default=None,
        help=(
            "Evaluate from an existing saved checkpoint tinker path (e.g. 'tinker://.../weights/...') and skip training."
        ),
    )
    ap.add_argument("--output-dir", type=Path, default=Path("tinker_runs_finetuned"))
    ap.add_argument(
        "--summary-name",
        default=None,
        help=(
            "Filename for the per-task summary JSON within --output-dir "
            "(default: task_<task>_summary.json). Use this to avoid collisions when running multiple terminals."
        ),
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output files for the same run_name.",
    )
    ap.add_argument("--run-name", default=None, help="Override run_name prefix (auto if omitted).")

    ap.add_argument(
        "--few-shot",
        action="store_true",
        help="Prepend a fixed few-shot block (selected from the training split by default) to every eval prompt.",
    )
    ap.add_argument(
        "--few-shot-split",
        default="train",
        choices=["train", "test"],
        help="Dataset split used to pick few-shot examples (default: train).",
    )
    ap.add_argument(
        "--few-shot-per-class",
        type=int,
        default=1,
        help="Number of few-shot examples per gold label (default: 1 => total 3 examples).",
    )
    ap.add_argument("--few-shot-seed", type=int, default=42, help="Seed used when few-shot strategy is random.")
    ap.add_argument(
        "--few-shot-strategy",
        default="shortest",
        choices=["shortest", "random"],
        help="How to pick few-shot examples per class (default: shortest by prompt token length).",
    )
    args = ap.parse_args()

    if args.eval_max_tokens is None:
        args.eval_max_tokens = 1000 if args.prompt_style == "reasoned" else 100
    if args.eval_stop is None:
        args.eval_stop = "]]|\\n\\n\\n" if args.prompt_style == "reasoned" else "]]|\\n\\n"

    # Reuse the same env-var scheme as `task_runner.py` (TINKER_API_KEY_<NAME>).
    # If TINKER_API_KEY is already set, we leave it as-is.
    if not os.getenv("TINKER_API_KEY"):
        configure_api(int(args.task))

    train_params = TrainParams(
        base_model=args.base_model,
        rank=args.rank,
        seed=args.seed,
        train_mlp=bool(args.train_mlp),
        train_attn=bool(args.train_attn),
        train_unembed=bool(args.train_unembed),
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        epochs=args.epochs,
        batch_size=args.batch_size,
        balance_classes=bool(args.balance_classes),
        max_train_examples=args.max_train_examples,
        max_seq_len=int(args.max_seq_len),
    )
    eval_params = EvalParams(
        split=args.eval_split,
        max_tokens=args.eval_max_tokens,
        temperature=args.eval_temperature,
        top_p=args.eval_top_p,
        stop=[s for s in str(args.eval_stop).split("|") if s],
    )
    val_params = ValParams(
        enabled=bool(args.eval_on_val),
        ratio=float(args.val_ratio),
        max_examples=int(args.val_max_examples) if args.val_max_examples is not None else None,
        early_stop_patience=int(args.early_stop_patience),
        early_stop_metric=str(args.early_stop_metric),
    )

    tp_tag = _format_tp(eval_params.temperature, eval_params.top_p, eval_params.max_tokens)
    did_train = not bool(args.eval_from)
    conversion_only = bool(did_train and args.resume_from and float(args.epochs) == 0.0)
    did_update_weights = bool(did_train and float(args.epochs) > 0.0)
    mode = "eval_from_checkpoint" if args.eval_from else ("convert_only" if conversion_only else "train")

    service_client = tinker.ServiceClient()
    rest_client = service_client.create_rest_client()

    weights_info = None
    weights_info_source = str(args.eval_from or args.resume_from or "")
    if weights_info_source:
        weights_info = rest_client.get_weights_info_by_tinker_path(weights_info_source).result()
        base_model_name = weights_info.base_model
        inferred_rank = int(weights_info.lora_rank) if weights_info.is_lora and weights_info.lora_rank else None
        rank_for_name = inferred_rank if inferred_rank is not None else train_params.rank
        training_type = "LoRA" if weights_info.is_lora else "Base"
    else:
        base_model_name = train_params.base_model
        rank_for_name = train_params.rank
        training_type = "LoRA"

    run_prefix = args.run_name or f"tinker_lora_{base_model_name.split('/')[-1].lower()}_r{rank_for_name}"
    fs_tag = f"_fs{int(args.few_shot_per_class)}pc" if args.few_shot else ""
    run_name = f"{run_prefix}_{args.prompt_style}{fs_tag}_{tp_tag}"
    checkpoint_tag = args.checkpoint_tag or f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    checkpoint_prefix = f"{run_name}-{checkpoint_tag}"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / (str(args.summary_name) if args.summary_name else f"task_{args.task}_summary.json")

    def _paths_for(rn: str) -> tuple[Path, Path, Path]:
        return (
            args.output_dir / f"{rn}.task{args.task}.jsonl",
            args.output_dir / f"{rn}.summary.json",
            args.output_dir / f"{rn}.trainlog.json",
        )

    records_path, run_summary_path, train_log_path = _paths_for(run_name)
    if not args.overwrite and any(p.exists() for p in (records_path, run_summary_path, train_log_path)):
        if args.run_name is None:
            run_name = f"{run_name}_{checkpoint_tag}"
            checkpoint_prefix = f"{run_name}-{checkpoint_tag}"
            records_path, run_summary_path, train_log_path = _paths_for(run_name)
        else:
            raise SystemExit(
                f"Refusing to overwrite existing outputs for run_name='{run_name}'. "
                f"Pick a new --run-name, or pass --overwrite."
            )

    # Tokenizer runs locally; training/inference compute runs on Tinker.
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)

    few_shot_examples: list[dict[str, Any]] = []
    few_shot_prefix = ""
    if args.few_shot:
        few_shot_examples = _select_few_shot_examples(
            tokenizer,
            split=str(args.few_shot_split),
            per_class=int(args.few_shot_per_class),
            seed=int(args.few_shot_seed),
            strategy=str(args.few_shot_strategy),
            prompt_style=str(args.prompt_style),
        )
        # We expect at least one per label; otherwise the "one of each type" requirement isn't met.
        if {x["gold_label"] for x in few_shot_examples} != set(ALLOWED_LABELS):
            raise SystemExit(
                f"Few-shot requested but could not find 1 example per label in split='{args.few_shot_split}'."
            )
        chunks: list[str] = []
        for ex in few_shot_examples:
            chunks.append(
                build_prompt(ex["question"], ex["answer"], args.prompt_style)
                + _few_shot_completion_text(label=str(ex["gold_label"]), prompt_style=str(args.prompt_style))
            )
        few_shot_prefix = "\n\n".join(chunks).rstrip() + "\n\n"

    # Training loop (unless --eval-from is provided).
    training_client = None
    train_metrics: list[dict[str, Any]] = []
    saved_epoch_paths: list[str] = []
    removed_overlap = 0
    counts: dict[str, int] = {}
    train_time_sec = None
    saved_state_path = None
    saved_sampler_path = None
    training_run_id = None

    if did_train:
        if not (train_params.train_mlp or train_params.train_attn or train_params.train_unembed):
            raise SystemExit("At least one of train-mlp/train-attn/train-unembed must be enabled.")

        ds_train = load_dataset("ailsntua/QEvasion")["train"]
        if train_params.max_train_examples is not None:
            ds_train = ds_train.select(range(int(train_params.max_train_examples)))
        ds_train, removed_overlap = _drop_any_train_rows_overlapping_test(ds_train)

        labels = [_example_label(ex) for ex in ds_train]
        counts = {lbl: labels.count(lbl) for lbl in ALLOWED_LABELS}

        rng = random.Random(train_params.seed)
        indices = list(range(len(ds_train)))
        rng.shuffle(indices)
        if train_params.balance_classes:
            indices = _balanced_indices(labels, rng)

        steps_per_epoch = math.ceil(len(indices) / train_params.batch_size) if len(indices) else 0
        total_steps = math.ceil(steps_per_epoch * train_params.epochs) if steps_per_epoch else 0

        # Create training client on Tinker (optionally resume from a checkpoint).
        if args.resume_from:
            training_client = service_client.create_training_client_from_state_with_optimizer(
                str(args.resume_from),
                user_metadata={"project": "qevasion", "run_name": run_name, "resume_from": str(args.resume_from)},
            )
        else:
            training_client = service_client.create_lora_training_client(
                base_model=train_params.base_model,
                rank=train_params.rank,
                seed=train_params.seed,
                train_mlp=train_params.train_mlp,
                train_attn=train_params.train_attn,
                train_unembed=train_params.train_unembed,
                user_metadata={"project": "qevasion", "run_name": run_name},
            )
        training_run_id = str(getattr(training_client, "model_id", "") or "")

        adam = types.AdamParams(
            learning_rate=train_params.learning_rate,
            weight_decay=train_params.weight_decay,
            grad_clip_norm=train_params.grad_clip_norm,
        )

        start_train = time.time()
        cursor = 0
        best_val = None
        epochs_no_improve = 0

        # Create validation split (stratified-ish by label via per-label sampling).
        val_indices: list[int] = []
        train_only_indices: list[int] = indices
        if val_params.enabled:
            by_label: dict[str, list[int]] = {lbl: [] for lbl in ALLOWED_LABELS}
            for i in range(len(ds_train)):
                lbl = labels[i]
                if lbl in by_label:
                    by_label[lbl].append(i)
            for lbl, idxs in by_label.items():
                rng.shuffle(idxs)
                take = int(math.floor(len(idxs) * val_params.ratio))
                val_indices.extend(idxs[:take])
            val_indices = sorted(set(val_indices))
            if val_params.max_examples is not None and len(val_indices) > val_params.max_examples:
                rng.shuffle(val_indices)
                val_indices = val_indices[: val_params.max_examples]
            val_set = set(val_indices)
            train_only_indices = [i for i in indices if i not in val_set]
            # if balancing, keep training indices balanced but exclude validation indices
            if train_params.balance_classes:
                labels_train_only = [labels[i] for i in train_only_indices]
                # remap to a smaller index list for balanced sampling
                remap = {j: train_only_indices[j] for j in range(len(train_only_indices))}
                balanced = _balanced_indices(labels_train_only, rng)
                train_only_indices = [remap[j] for j in balanced]

        for step in range(total_steps):
            batch_idx = []
            for _ in range(train_params.batch_size):
                batch_idx.append(train_only_indices[cursor % len(train_only_indices)])
                cursor += 1

            batch_targets: list[list[int]] = []
            batch_prompts: list[list[int]] = []

            for i in batch_idx:
                ex = ds_train[int(i)]
                lbl = _example_label(ex)
                if lbl not in ALLOWED_LABELS:
                    continue
                question = str(ex.get("question") or "")
                answer = str(ex.get("interview_answer") or "")
                prompt_text = build_prompt(question, answer, args.prompt_style)
                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
                if args.prompt_style == "reasoned":
                    target_text = f" [[FINAL: {lbl}]]"
                else:
                    target_text = f" {lbl}]]"
                label_ids = tokenizer.encode(target_text, add_special_tokens=False)
                batch_prompts.append(prompt_ids)
                batch_targets.append(label_ids)

            if not batch_targets:
                continue

            # Pad to a consistent sequence length within a batch to satisfy training backend requirements.
            def effective_len(prompt_ids: list[int], label_ids: list[int]) -> int:
                full_len = len(prompt_ids) + len(label_ids)
                return min(full_len, train_params.max_seq_len)

            max_seq = max(effective_len(p, l) for p, l in zip(batch_prompts, batch_targets))
            batch_data: list[types.Datum] = []
            for prompt_ids, label_ids in zip(batch_prompts, batch_targets):
                batch_data.append(
                    _make_datum_from_ids(
                        tokenizer,
                        prompt_ids=prompt_ids,
                        label_ids=label_ids,
                        max_seq_len=train_params.max_seq_len,
                        pad_to=max_seq,
                    )
                )

            fw = training_client.forward_backward(batch_data, "cross_entropy").result()
            op = training_client.optim_step(adam).result()
            epoch = (step // steps_per_epoch) + 1 if steps_per_epoch else 1
            train_metrics.append(
                {
                    "step": step,
                    "epoch": epoch,
                    "batch_size": len(batch_data),
                    "fw_metrics": fw.metrics,
                    "optim_metrics": getattr(op, "metrics", None),
                }
            )

            # Epoch boundary actions.
            at_epoch_end = steps_per_epoch and ((step + 1) % steps_per_epoch == 0)
            if at_epoch_end:
                if args.save_state_every_epoch:
                    try:
                        path = training_client.save_state(f"{checkpoint_prefix}-epoch{epoch:02d}").result().path
                        saved_epoch_paths.append(path)
                    except Exception as exc:
                        train_metrics.append(
                            {"epoch_end_save_failed": epoch, "checkpoint_name": f"{checkpoint_prefix}-epoch{epoch:02d}", "error": str(exc)}
                        )

                if val_params.enabled and val_indices:
                    # Evaluate on held-out validation with the current weights.
                    val_sampler = training_client.save_weights_and_get_sampling_client()
                    golds: list[str] = []
                    preds: list[str] = []
                    for row_idx in val_indices:
                        sample = ds_train[int(row_idx)]
                        question = str(sample.get("question") or "")
                        answer = str(sample.get("interview_answer") or "")
                        gold = _example_label(sample)
                        prompt_text = build_prompt(question, answer, args.prompt_style)
                        prompt = types.ModelInput.from_ints(
                            tokenizer.encode(prompt_text, add_special_tokens=True)
                        )
                        params = types.SamplingParams(
                            max_tokens=eval_params.max_tokens,
                            temperature=eval_params.temperature,
                            top_p=eval_params.top_p,
                            stop=eval_params.stop,
                        )
                        try:
                            result = val_sampler.sample(prompt=prompt, sampling_params=params, num_samples=1).result()
                            decoded = tokenizer.decode(result.sequences[0].tokens).strip()
                        except Exception:
                            decoded = ""
                        pred = normalize_label(decoded)
                        golds.append(gold)
                        preds.append(pred)

                    metrics = _compute_metrics(golds, preds)
                    train_metrics.append({"epoch_end_eval": epoch, "val_metrics": metrics})

                    cur = float(metrics.get(val_params.early_stop_metric, 0.0))
                    if best_val is None or cur > best_val + 1e-6:
                        best_val = cur
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1
                        if val_params.early_stop_patience > 0 and epochs_no_improve >= val_params.early_stop_patience:
                            break

        train_time_sec = time.time() - start_train

        # Save a reusable checkpoint at the end of training (robust default).
        # IMPORTANT: SamplingClient requires a `sampler_weights` path, which is produced by
        # `save_weights_for_sampler` (not `save_state`, which creates a `weights` path).
        final_checkpoint_name = f"{checkpoint_prefix}-final"
        if args.save_final:
            try:
                saved_sampler_path = training_client.save_weights_for_sampler(final_checkpoint_name).result().path
            except Exception as exc:
                train_metrics.append(
                    {"final_sampler_save_failed": True, "checkpoint_name": final_checkpoint_name, "error": str(exc)}
                )
                saved_sampler_path = None

        # Optional: also save a training checkpoint (for later resume-with-optimizer).
        if args.save_state_name:
            try:
                saved_state_path = training_client.save_state(str(args.save_state_name)).result().path
            except Exception as exc:
                train_metrics.append(
                    {"final_training_save_failed": True, "checkpoint_name": str(args.save_state_name), "error": str(exc)}
                )
                saved_state_path = None

        # Prefer evaluating via persistent sampler checkpoint if available; otherwise fall back to ephemeral weights.
        if saved_sampler_path:
            sampling_client = service_client.create_sampling_client(model_path=str(saved_sampler_path))
        else:
            sampling_client = training_client.save_weights_and_get_sampling_client()
    else:
        # Eval-only from a persistent checkpoint path.
        eval_from = str(args.eval_from)
        try:
            parsed = types.ParsedCheckpointTinkerPath.from_tinker_path(eval_from)
        except Exception:
            parsed = None
        if parsed is not None and parsed.checkpoint_type == "training":
            # Users often copy the "training" checkpoint path from the UI, but SamplingClient requires `sampler_weights`.
            eval_from = eval_from.replace("/weights/", "/sampler_weights/")
        sampling_client = service_client.create_sampling_client(model_path=eval_from)
        saved_sampler_path = eval_from

    epochs_completed = 0.0
    if did_train and train_metrics:
        epochs_seen = [
            int(m.get("epoch"))
            for m in train_metrics
            if isinstance(m, dict) and isinstance(m.get("epoch"), (int, float))
        ]
        if epochs_seen:
            epochs_completed = float(max(epochs_seen))

    # Evaluate (same structure as task_runner outputs).
    dataset = load_dataset("ailsntua/QEvasion")[eval_params.split]
    processed = 0
    correct = 0
    start_eval = time.time()

    with records_path.open("w", encoding="utf-8") as fout:
        for row_idx in range(len(dataset)):
            sample = dataset[int(row_idx)]
            question, answer, _ = _get_question_answer_label(sample)
            gold = sample.get("clarity_label") or sample.get("label")

            prompt_text = f"{few_shot_prefix}{build_prompt(question, answer, args.prompt_style)}"
            prompt = types.ModelInput.from_ints(tokenizer.encode(prompt_text, add_special_tokens=True))
            params = types.SamplingParams(
                max_tokens=eval_params.max_tokens,
                temperature=eval_params.temperature,
                top_p=eval_params.top_p,
                stop=eval_params.stop,
            )

            try:
                result = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=1).result()
                decoded = tokenizer.decode(result.sequences[0].tokens).strip()
            except Exception as exc:  # pragma: no cover
                decoded = f"ERROR: {exc}"

            predicted_label = normalize_label(decoded)
            processed += 1
            if gold and predicted_label == gold:
                correct += 1

            record = {
                "dataset_index": row_idx,
                "question": question,
                "answer": answer,
                "prompt": prompt_text,
                "raw_model_text": decoded,
                "predicted_label": predicted_label,
                "gold_label": gold,
                "run_name": run_name,
                "model": base_model_name,
                "teammate": "Tinker-LoRA",
                "training_type": training_type,
                "notes": (
                    f"eval_only_from={saved_sampler_path}"
                    if args.eval_from
                    else f"rank={rank_for_name}, epochs={train_params.epochs}, balanced={train_params.balance_classes}"
                ),
                "few_shot": {
                    "enabled": bool(args.few_shot),
                    "split": str(args.few_shot_split),
                    "per_class": int(args.few_shot_per_class),
                    "strategy": str(args.few_shot_strategy),
                    "seed": int(args.few_shot_seed),
                    "examples": [
                        {"dataset_index": int(x["dataset_index"]), "gold_label": x["gold_label"]}
                        for x in few_shot_examples
                    ],
                },
                # For inference, the important reusable artifact is the sampler_weights path.
                "tinker_saved_state": saved_sampler_path or saved_state_path or None,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    eval_time_sec = time.time() - start_eval

    summary_entry = {
        "task_index": args.task,
        "teammate": "Tinker-LoRA",
        "run_name": run_name,
        "model": base_model_name,
        "notes": (
            f"Eval-only from checkpoint: {args.eval_from}"
            if args.eval_from
            else f"LoRA via Tinker training_client (rank={rank_for_name})"
        ),
        "training_type": training_type,
        "prompt_style": args.prompt_style,
        "split": eval_params.split,
        "limit": None,
        "processed": processed,
        "correct": correct,
        "accuracy": (correct / processed) if processed else None,
        "records_path": str(records_path).replace("/", "\\"),
        "runtime_sec": eval_time_sec,
        "sampling_params": {
            "max_tokens": eval_params.max_tokens,
            "temperature": eval_params.temperature,
            "top_p": eval_params.top_p,
            "stop": eval_params.stop,
        },
        "training_params": {
            "mode": mode,
            "eval_only": bool(args.eval_from) or conversion_only,
            "conversion_only": conversion_only,
            "did_update_weights": did_update_weights,
            "resume_from": str(args.resume_from) if args.resume_from else None,
            "eval_from": str(args.eval_from) if args.eval_from else None,
            "inherited_hint_balanced": (
                ("bal" in str(args.resume_from).lower()) if args.resume_from else None
            ),
            "few_shot": {
                "enabled": bool(args.few_shot),
                "split": str(args.few_shot_split),
                "per_class": int(args.few_shot_per_class),
                "strategy": str(args.few_shot_strategy),
                "seed": int(args.few_shot_seed),
                "examples": few_shot_examples,
            },
            "checkpoint_tag": checkpoint_tag,
            "checkpoint_prefix": checkpoint_prefix,
            "final_sampler_checkpoint_path": saved_sampler_path,
            "final_training_checkpoint_path": saved_state_path,
            "training_run_id": training_run_id,
            "rank": rank_for_name,
            "seed": train_params.seed if did_update_weights else None,
            "train_mlp": train_params.train_mlp if did_update_weights else None,
            "train_attn": train_params.train_attn if did_update_weights else None,
            "train_unembed": train_params.train_unembed if did_update_weights else None,
            "learning_rate": train_params.learning_rate if did_update_weights else None,
            "weight_decay": train_params.weight_decay if did_update_weights else None,
            "grad_clip_norm": train_params.grad_clip_norm if did_update_weights else None,
            "epochs": train_params.epochs if did_train else None,
            "epochs_completed": epochs_completed if did_train else None,
            "batch_size": train_params.batch_size if did_update_weights else None,
            "balanced": train_params.balance_classes if did_update_weights else None,
            "train_time_sec": train_time_sec if did_update_weights else None,
            "class_counts": counts,
            "removed_test_overlap_count": removed_overlap,
            "saved_state_path": saved_state_path,
            "saved_epoch_paths": saved_epoch_paths,
        },
    }

    if did_train:
        train_log_path.write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")
    run_summary_path.write_text(json.dumps([summary_entry], indent=2), encoding="utf-8")

    # Append/update per-task summary so analysis scripts can pick up fine-tuned runs.
    # Protect against concurrent terminals with a simple lock file.
    lock_path = summary_path.with_suffix(summary_path.suffix + ".lock")
    lock_fd = _acquire_lock(lock_path, timeout_sec=60.0)
    try:
        if lock_fd is None:
            print(
                f"[warn] Could not acquire lock for {summary_path} within 60s; "
                f"leaving it unchanged. Per-run summary still written: {run_summary_path}"
            )
        else:
            existing: list[dict[str, Any]] = []
            if summary_path.exists():
                try:
                    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        existing = [x for x in loaded if isinstance(x, dict)]
                except Exception:
                    existing = []
            existing = [x for x in existing if x.get("run_name") != run_name]
            existing.append(summary_entry)
            summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    finally:
        _release_lock(lock_path, lock_fd)

    print(f"Wrote records: {records_path}")
    print(f"Wrote summary: {summary_path}")
    print(f"Wrote per-run summary: {run_summary_path}")
    if did_train:
        print(f"Wrote training log: {train_log_path}")
        if saved_sampler_path:
            print(f"Saved final sampler checkpoint: {saved_sampler_path}")
        else:
            print("No sampler checkpoint saved (ephemeral weights were used for evaluation).")
        if saved_state_path:
            print(f"Saved training checkpoint (for resume): {saved_state_path}")
        if training_run_id:
            print(f"Training run id: {training_run_id}")
    else:
        if saved_sampler_path:
            print(f"Evaluated from sampler checkpoint: {saved_sampler_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
