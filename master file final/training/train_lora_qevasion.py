from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    TrainingArguments,
)

try:
    from trl import SFTTrainer  # type: ignore
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing training deps. Install: `python -m pip install -r training/requirements-train.txt`"
    ) from exc


ALLOWED_LABELS = ("Clear Reply", "Clear Non-Reply", "Ambivalent")


def build_base_prompt(question: str, answer: str) -> str:
    # Mirrors the `base` prompt in `task_runner.py` (keeps format compatible with existing parsing/stops).
    return (
        "Classify the clarity of the president's answer as one of:\n"
        "- Clear Reply\n"
        "- Clear Non-Reply\n"
        "- Ambivalent\n\n"
        "Output ONLY your answer in this exact format: [[FINAL: <label>]]\n"
        "Do not include any other text.\n\n"
        f"Question: {question}\n\n"
        f"Answer: {answer}\n\n"
        "[[FINAL:"
    )


def example_to_text(example: dict) -> str:
    question = example.get("question") or ""
    answer = example.get("interview_answer") or example.get("answer") or ""
    label = example.get("clarity_label") or example.get("label") or ""
    if label not in ALLOWED_LABELS:
        # Skip silently (shouldn't happen for QEvasion train/test).
        label = "Ambivalent"
    # Training target continues right after `[[FINAL:`
    return build_base_prompt(question, answer) + f" {label}]]"


def stratified_split(ds: Dataset, test_size: float, seed: int) -> tuple[Dataset, Dataset]:
    # HuggingFace Datasets supports stratify_by_column.
    if "label" in ds.column_names:
        return tuple(
            ds.train_test_split(test_size=test_size, seed=seed, stratify_by_column="label").values()
        )  # type: ignore[return-value]
    if "clarity_label" in ds.column_names:
        return tuple(
            ds.train_test_split(
                test_size=test_size, seed=seed, stratify_by_column="clarity_label"
            ).values()
        )  # type: ignore[return-value]
    return tuple(ds.train_test_split(test_size=test_size, seed=seed).values())  # type: ignore[return-value]


def balance_by_upsampling(ds: Dataset, label_col: str) -> Dataset:
    counts = {}
    for lbl in ALLOWED_LABELS:
        counts[lbl] = int(sum(1 for x in ds[label_col] if x == lbl))
    max_c = max(counts.values()) if counts else 0

    parts: list[Dataset] = []
    for lbl in ALLOWED_LABELS:
        subset = ds.filter(lambda ex, l=lbl: ex[label_col] == l)
        c = counts[lbl]
        if c == 0:
            continue
        reps = int(math.ceil(max_c / c))
        for _ in range(reps):
            parts.append(subset)
    if not parts:
        return ds
    combined = Dataset.from_dict(parts[0].to_dict())
    for p in parts[1:]:
        combined = Dataset.from_dict({k: combined[k] + p[k] for k in combined.column_names})
    return combined.shuffle(seed=1337)


@dataclass(frozen=True)
class TrainConfig:
    base_model: str
    out_dir: Path
    epochs: int
    lr: float
    max_seq_len: int
    per_device_train_batch: int
    per_device_eval_batch: int
    grad_accum: int
    weight_decay: float
    warmup_ratio: float
    seed: int
    val_ratio: float
    balance_classes: bool
    lora_r: int
    lora_alpha: int
    lora_dropout: float


def infer_target_modules(model: torch.nn.Module) -> list[str]:
    # Works for many decoder-only LLMs; safe even if some modules don't exist.
    candidates = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    names = set()
    for n, _ in model.named_modules():
        leaf = n.split(".")[-1]
        if leaf in candidates:
            names.add(leaf)
    # Prefer a stable ordering.
    return [c for c in candidates if c in names]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--per-device-train-batch", type=int, default=1)
    ap.add_argument("--per-device-eval-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--balance-classes", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    args = ap.parse_args()

    cfg = TrainConfig(
        base_model=args.base_model,
        out_dir=args.out_dir,
        epochs=args.epochs,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
        per_device_train_batch=args.per_device_train_batch,
        per_device_eval_batch=args.per_device_eval_batch,
        grad_accum=args.grad_accum,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        val_ratio=args.val_ratio,
        balance_classes=bool(args.balance_classes),
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available in this environment. Fine-tuning Qwen3-8B needs a GPU.\n"
            "Run this script on a CUDA box (or switch to a much smaller model)."
        )

    os.makedirs(cfg.out_dir, exist_ok=True)
    adapter_dir = cfg.out_dir / "adapter"
    logs_dir = cfg.out_dir / "logs"

    ds = load_dataset("ailsntua/QEvasion")["train"]
    # Safety guard: ensure we never train on examples that appear in the `test` split
    # (should be disjoint already, but enforce anyway).
    test = load_dataset("ailsntua/QEvasion")["test"]
    def norm(s: str) -> str:
        return " ".join((s or "").split())
    test_fps = {(norm(ex.get("question") or ""), norm(ex.get("interview_answer") or "")) for ex in test}
    keep = []
    removed_overlap = 0
    for i in range(len(ds)):
        ex = ds[int(i)]
        fp = (norm(ex.get("question") or ""), norm(ex.get("interview_answer") or ""))
        if fp in test_fps:
            removed_overlap += 1
            continue
        keep.append(i)
    ds = ds.select(keep)
    label_col = "label" if "label" in ds.column_names else "clarity_label"
    train_ds, val_ds = stratified_split(ds, test_size=cfg.val_ratio, seed=cfg.seed)
    if cfg.balance_classes:
        train_ds = balance_by_upsampling(train_ds, label_col=label_col)

    # Convert to text-only SFT dataset.
    train_text = train_ds.map(lambda ex: {"text": example_to_text(ex)}, remove_columns=train_ds.column_names)
    val_text = val_ds.map(lambda ex: {"text": example_to_text(ex)}, remove_columns=val_ds.column_names)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    target_modules = infer_target_modules(model)
    if not target_modules:
        raise SystemExit(
            "Could not infer LoRA target modules for this model. "
            "Update `infer_target_modules` for this architecture."
        )

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    train_args = TrainingArguments(
        output_dir=str(adapter_dir),
        per_device_train_batch_size=cfg.per_device_train_batch,
        per_device_eval_batch_size=cfg.per_device_eval_batch,
        gradient_accumulation_steps=cfg.grad_accum,
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        logging_dir=str(logs_dir),
        logging_steps=25,
        save_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=cfg.seed,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        report_to=[],
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=train_args,
        train_dataset=train_text,
        eval_dataset=val_text,
        dataset_text_field="text",
        max_seq_length=cfg.max_seq_len,
        data_collator=collator,
        packing=False,
    )
    trainer.train()
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved adapter to: {adapter_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
