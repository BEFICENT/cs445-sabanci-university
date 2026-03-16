from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

try:
    import tiktoken  # type: ignore
except Exception:  # pragma: no cover
    tiktoken = None


ALLOWED_LABELS = ("Clear Reply", "Clear Non-Reply", "Ambivalent")
UNKNOWN_LABEL = "Unknown"


MODEL_PRICES_PER_1M_TOKENS_USD = {
    "Qwen/Qwen3-4B-Instruct-2507": (0.07, 0.22, 0.22),
    "Qwen/Qwen3-8B": (0.13, 0.40, 0.40),
    "Qwen/Qwen3-30B-A3B": (0.12, 0.30, 0.36),
    "Qwen/Qwen3-VL-30B-A3B-Instruct": (0.18, 0.44, 0.53),
    "Qwen/Qwen3-32B": (0.49, 1.47, 1.47),
    "Qwen/Qwen3-235B-Instruct-2507": (0.68, 1.70, 2.04),
    "Qwen/Qwen3-VL-235B-A22B-Instruct": (1.02, 2.56, 3.07),
    "meta-llama/Llama-3.2-1B": (0.03, 0.09, 0.09),
    "meta-llama/Llama-3.2-3B": (0.06, 0.18, 0.18),
    "meta-llama/Llama-3.1-8B": (0.13, 0.40, 0.40),
    "meta-llama/Llama-3.1-70B": (1.05, 3.16, 3.16),
    "deepseek-ai/DeepSeek-V3.1": (1.13, 2.81, 3.38),
    "gpt-oss/GPT-OSS-120B": (0.18, 0.44, 0.52),
    "gpt-oss/GPT-OSS-20B": (0.12, 0.30, 0.36),
    "moonshotai/Kimi-K2-Thinking": (0.98, 2.44, 2.93),
}


def canonicalize_model_for_pricing(model: str) -> str | None:
    if not model:
        return None

    # Already matches a known pricing key.
    if model in MODEL_PRICES_PER_1M_TOKENS_USD:
        return model

    # Normalize Instruct suffixes.
    for base in [
        "meta-llama/Llama-3.2-1B",
        "meta-llama/Llama-3.2-3B",
        "meta-llama/Llama-3.1-8B",
        "meta-llama/Llama-3.1-70B",
    ]:
        if model.startswith(base):
            return base

    # Best-effort mapping for variants not in the table.
    if model.startswith("meta-llama/Llama-3.3-70B"):
        return "meta-llama/Llama-3.1-70B"
    if model.startswith("meta-llama/Llama-3.2-1B"):
        return "meta-llama/Llama-3.2-1B"
    if model.startswith("meta-llama/Llama-3.2-3B"):
        return "meta-llama/Llama-3.2-3B"
    if model.startswith("meta-llama/Llama-3.1-8B"):
        return "meta-llama/Llama-3.1-8B"

    # gpt-oss naming variants (common provider aliases).
    if model.lower() == "openai/gpt-oss-20b":
        return "gpt-oss/GPT-OSS-20B"
    if model.lower() == "openai/gpt-oss-120b":
        return "gpt-oss/GPT-OSS-120B"

    # DeepSeek variants.
    if model.startswith("deepseek-ai/DeepSeek-V3.1"):
        return "deepseek-ai/DeepSeek-V3.1"

    # Moonshot variants.
    if model.startswith("moonshotai/Kimi-K2-Thinking"):
        return "moonshotai/Kimi-K2-Thinking"

    # Qwen naming variants (Base/Instruct/VL share pricing in the provided table).
    if model.startswith("Qwen/Qwen3-4B"):
        return "Qwen/Qwen3-4B-Instruct-2507"
    if model.startswith("Qwen/Qwen3-8B"):
        return "Qwen/Qwen3-8B"
    if model.startswith("Qwen/Qwen3-30B-A3B"):
        return "Qwen/Qwen3-30B-A3B"
    if model.startswith("Qwen/Qwen3-32B"):
        return "Qwen/Qwen3-32B"
    if model.startswith("Qwen/Qwen3-235B"):
        return "Qwen/Qwen3-235B-Instruct-2507"
    if model.startswith("Qwen/Qwen3-VL-30B"):
        return "Qwen/Qwen3-VL-30B-A3B-Instruct"
    if model.startswith("Qwen/Qwen3-VL-235B"):
        return "Qwen/Qwen3-VL-235B-A22B-Instruct"

    return None


RUN_NAME_RE = re.compile(
    # Optional trailing few-shot suffix is used by `task_runner.py`: "..._m100_fs1pc".
    r"^(?P<run>.+)_t(?P<t>\d\d)_p(?P<p>\d\d)_m(?P<m>\d+)(?:_fs\d+pc)?$",
    re.IGNORECASE,
)
TASK_IN_FILENAME_RE = re.compile(r"\.task(?P<task>\d+)\.jsonl$", re.IGNORECASE)


def safe_div(n: float, d: float) -> float | None:
    if d == 0:
        return None
    return n / d


def token_count_estimate(text: str, *, encoder_name: str = "cl100k_base") -> int:
    if not text:
        return 0
    if tiktoken is None:
        return int(math.ceil(len(text) / 4))
    try:
        enc = tiktoken.get_encoding(encoder_name)
        return len(enc.encode(text))
    except Exception:
        return int(math.ceil(len(text) / 4))


def classify_miss_severity(gold: str, pred: str) -> str:
    if pred == gold:
        return "correct"
    if pred == UNKNOWN_LABEL or pred not in ALLOWED_LABELS:
        return "unknown"

    gold_is_clear = gold in ("Clear Reply", "Clear Non-Reply")
    pred_is_clear = pred in ("Clear Reply", "Clear Non-Reply")

    if gold_is_clear and pred_is_clear:
        return "polar_miss"
    return "slight_miss"


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            yield json.loads(s)


def find_tinker_run_roots(root: Path) -> list[Path]:
    return sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith("tinker_runs")])


def find_summary_files(run_root: Path) -> list[Path]:
    # Baseline runs use `task_<N>_summary.json`.
    # Fine-tune / conversion helpers may write:
    # - `task_<N>_summary_*.json` (customized filenames to avoid collisions)
    # - `<run_name>.summary.json` (per-run summary)
    patterns = [
        "task_*_summary.json",
        "task_*_summary*.json",
        "*.summary.json",
    ]
    out: set[Path] = set()
    for pat in patterns:
        out.update(run_root.glob(pat))
    return sorted(out)


def find_jsonl_files(run_root: Path) -> list[Path]:
    return sorted(run_root.glob("*.jsonl"))


@dataclass(frozen=True)
class SummaryEntry:
    run_name: str
    task_index: int
    model: str
    teammate: str
    training_type: str | None
    prompt_style: str | None
    notes: str | None
    processed: int | None
    correct: int | None
    accuracy: float | None
    runtime_sec: float | None
    sampling_temperature: float | None
    sampling_top_p: float | None
    sampling_max_tokens: int | None
    records_path: str | None
    training_params: dict[str, Any] | None


def load_summaries(run_root: Path) -> dict[tuple[str, int], SummaryEntry]:
    out: dict[tuple[str, int], SummaryEntry] = {}
    source_by_key: dict[tuple[str, int], Path] = {}

    def _priority(p: Path) -> int:
        name = p.name.lower()
        if name.startswith("task_") and "summary" in name:
            return 2
        if name.endswith(".summary.json"):
            return 1
        return 0

    def _completeness(s: SummaryEntry) -> int:
        fields = (
            s.training_type,
            s.prompt_style,
            s.notes,
            s.processed,
            s.correct,
            s.accuracy,
            s.runtime_sec,
            s.sampling_temperature,
            s.sampling_top_p,
            s.sampling_max_tokens,
            s.records_path,
        )
        return sum(1 for v in fields if v is not None and str(v) != "")

    for path in find_summary_files(run_root):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for row in data:
            if not isinstance(row, dict):
                continue
            run_name = str(row.get("run_name", "")).strip()
            if not run_name:
                continue
            task_index = int(row.get("task_index", 0))
            sp = row.get("sampling_params") or {}
            tp = row.get("training_params")
            if not isinstance(tp, dict):
                tp = None
            entry = SummaryEntry(
                run_name=run_name,
                task_index=task_index,
                model=str(row.get("model") or ""),
                teammate=str(row.get("teammate") or ""),
                training_type=row.get("training_type"),
                prompt_style=row.get("prompt_style"),
                notes=row.get("notes"),
                processed=row.get("processed"),
                correct=row.get("correct"),
                accuracy=row.get("accuracy"),
                runtime_sec=row.get("runtime_sec"),
                sampling_temperature=sp.get("temperature"),
                sampling_top_p=sp.get("top_p"),
                sampling_max_tokens=sp.get("max_tokens"),
                records_path=row.get("records_path"),
                training_params=tp,
            )
            key = (run_name, task_index)
            if key not in out:
                out[key] = entry
                source_by_key[key] = path
                continue

            # De-dupe: we often have both a per-task summary and a per-run `*.summary.json`.
            # Never treat these as separate runs; pick the "better" one deterministically.
            prev = out[key]
            prev_src = source_by_key.get(key, path)
            if entry == prev:
                continue

            choose_new = False
            if _priority(path) != _priority(prev_src):
                choose_new = _priority(path) > _priority(prev_src)
            else:
                choose_new = _completeness(entry) > _completeness(prev)

            if choose_new:
                out[key] = entry
                source_by_key[key] = path
            else:
                # Keep existing. If they differ, log once for visibility.
                # (Most metrics are computed from JSONL anyway; summaries mainly provide metadata.)
                print(
                    f"[warn] Conflicting summaries for run_name={run_name!r} task_index={task_index}: "
                    f"keeping {prev_src.name}, ignoring {path.name}"
                )
    return out


def parse_run_name_meta(run_name: str) -> dict[str, Any]:
    m = RUN_NAME_RE.match(run_name)
    if not m:
        return {"temperature_tag": None, "top_p_tag": None, "max_tokens_tag": None}
    t = int(m.group("t"))
    p = int(m.group("p"))
    max_tokens = int(m.group("m"))
    return {
        # In `task_runner.py`, these tags are built via `str(value).replace(".", "")`:
        #   temperature: 0.0 -> "00", 0.5 -> "05", 1.2 -> "12"
        #   top_p:       0.7 -> "07", 1.0 -> "10"
        # so the intended scale is tenths (divide by 10), not hundredths.
        "temperature_tag": t / 10.0,
        "top_p_tag": p / 10.0,
        "max_tokens_tag": max_tokens,
    }


def task_index_from_filename(path: Path) -> int | None:
    m = TASK_IN_FILENAME_RE.search(path.name)
    if not m:
        return None
    return int(m.group("task"))


def sanitize_filename(s: str) -> str:
    s = re.sub(r"[^\w\-.]+", "_", s.strip())
    return s[:180] if len(s) > 180 else s


def compute_run_metrics(run_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries = load_summaries(run_root)
    rows_run: list[dict[str, Any]] = []
    rows_rec: list[dict[str, Any]] = []

    for jsonl_path in find_jsonl_files(run_root):
        task_index = task_index_from_filename(jsonl_path)
        first = None
        processed = 0
        correct = 0
        unknown = 0
        polar_miss = 0
        slight_miss = 0
        invalid_pred = 0
        prompt_tokens = 0
        completion_tokens = 0
        tp = {lbl: 0 for lbl in ALLOWED_LABELS}
        gold_counts = {lbl: 0 for lbl in ALLOWED_LABELS}
        pred_counts = {lbl: 0 for lbl in ALLOWED_LABELS}
        tp_ans = {lbl: 0 for lbl in ALLOWED_LABELS}
        gold_counts_ans = {lbl: 0 for lbl in ALLOWED_LABELS}
        pred_counts_ans = {lbl: 0 for lbl in ALLOWED_LABELS}

        for rec in iter_jsonl(jsonl_path):
            if first is None:
                first = rec
            processed += 1
            gold = rec.get("gold_label")
            pred = rec.get("predicted_label")
            gold = str(gold) if gold is not None else ""
            pred = str(pred) if pred is not None else ""
            if pred not in ALLOWED_LABELS and pred != UNKNOWN_LABEL:
                invalid_pred += 1
            severity = classify_miss_severity(gold, pred)
            if severity == "correct":
                correct += 1
            elif severity == "unknown":
                unknown += 1
            elif severity == "polar_miss":
                polar_miss += 1
            elif severity == "slight_miss":
                slight_miss += 1

            if gold in ALLOWED_LABELS:
                gold_counts[gold] += 1
                if pred in ALLOWED_LABELS:
                    pred_counts[pred] += 1
                    if pred == gold:
                        tp[gold] += 1

                # "Answered-only" view excludes Unknown/invalid predictions.
                if pred in ALLOWED_LABELS:
                    gold_counts_ans[gold] += 1
                    pred_counts_ans[pred] += 1
                    if pred == gold:
                        tp_ans[gold] += 1

            prompt = rec.get("prompt") or ""
            raw = rec.get("raw_model_text") or ""
            prompt_tokens += token_count_estimate(str(prompt))
            completion_tokens += token_count_estimate(str(raw))

            rows_rec.append(
                {
                    "run_root": run_root.name,
                    "file": str(jsonl_path),
                    "run_name": rec.get("run_name"),
                    "task_index": task_index,
                    "dataset_index": rec.get("dataset_index"),
                    "model": rec.get("model"),
                    "teammate": rec.get("teammate"),
                    "training_type": rec.get("training_type"),
                    "notes": rec.get("notes"),
                    "gold_label": gold,
                    "predicted_label": pred,
                    "severity": severity,
                }
            )

        if first is None:
            continue

        run_name = str(first.get("run_name") or jsonl_path.stem.split(".task")[0])
        model = str(first.get("model") or "")
        teammate = str(first.get("teammate") or "")
        training_type = first.get("training_type")
        notes = first.get("notes")

        meta = parse_run_name_meta(run_name)
        summary = summaries.get((run_name, task_index or 0))

        answered = processed - unknown
        accuracy_blunt = safe_div(correct, processed) or 0.0
        accuracy_if_answered = safe_div(correct, answered)
        unknown_rate = safe_div(unknown, processed) or 0.0

        def balanced_accuracy(tp_d: dict[str, int], gold_d: dict[str, int]) -> float:
            recalls = []
            for lbl in ALLOWED_LABELS:
                denom = gold_d[lbl]
                if denom <= 0:
                    continue
                recalls.append((tp_d[lbl] / denom) if denom else 0.0)
            return float(sum(recalls) / len(recalls)) if recalls else 0.0

        def macro_f1(tp_d: dict[str, int], gold_d: dict[str, int], pred_d: dict[str, int]) -> float:
            f1s = []
            for lbl in ALLOWED_LABELS:
                tp_v = tp_d[lbl]
                p = safe_div(tp_v, pred_d[lbl]) or 0.0
                r = safe_div(tp_v, gold_d[lbl]) or 0.0
                f1 = safe_div(2 * p * r, p + r) or 0.0
                f1s.append(f1)
            return float(sum(f1s) / len(f1s))

        def macro_precision(tp_d: dict[str, int], pred_d: dict[str, int]) -> float:
            ps = []
            for lbl in ALLOWED_LABELS:
                tp_v = tp_d[lbl]
                ps.append(safe_div(tp_v, pred_d[lbl]) or 0.0)
            return float(sum(ps) / len(ps)) if ps else 0.0

        balanced_acc = balanced_accuracy(tp, gold_counts)
        balanced_acc_answered = balanced_accuracy(tp_ans, gold_counts_ans)
        macro_f1_all = macro_f1(tp, gold_counts, pred_counts)
        macro_f1_answered = macro_f1(tp_ans, gold_counts_ans, pred_counts_ans)
        macro_prec_all = macro_precision(tp, pred_counts)
        macro_prec_answered = macro_precision(tp_ans, pred_counts_ans)

        canonical = canonicalize_model_for_pricing(model)
        price = MODEL_PRICES_PER_1M_TOKENS_USD.get(canonical) if canonical else None
        cost_est = None
        if price is not None:
            in_price, out_price, _ = price
            cost_est = (prompt_tokens / 1_000_000.0) * in_price + (
                completion_tokens / 1_000_000.0
            ) * out_price

        rows_run.append(
            {
                "run_root": run_root.name,
                "file": str(jsonl_path),
                "task_index": task_index,
                "run_name": run_name,
                "model": model,
                "model_price_key": canonical,
                "teammate": teammate,
                "training_type": training_type,
                "notes": notes,
                "processed": processed,
                "correct": correct,
                "accuracy_blunt": accuracy_blunt,
                "unknown": unknown,
                "unknown_rate": unknown_rate,
                "answered": answered,
                "accuracy_if_answered": accuracy_if_answered,
                "balanced_accuracy": balanced_acc,
                "balanced_accuracy_answered": balanced_acc_answered,
                "macro_precision": macro_prec_all,
                "macro_precision_answered": macro_prec_answered,
                "macro_f1": macro_f1_all,
                "macro_f1_answered": macro_f1_answered,
                "polar_miss": polar_miss,
                "slight_miss": slight_miss,
                "invalid_pred": invalid_pred,
                "prompt_tokens_est": prompt_tokens,
                "completion_tokens_est": completion_tokens,
                "total_tokens_est": prompt_tokens + completion_tokens,
                "cost_est_usd": cost_est,
                "cost_per_1k_examples_usd": (cost_est / (processed / 1000.0)) if cost_est else None,
                "cost_per_correct_usd": (cost_est / correct) if (cost_est and correct) else None,
                "run_temperature": summary.sampling_temperature if summary else None,
                "run_top_p": summary.sampling_top_p if summary else None,
                "run_max_tokens": summary.sampling_max_tokens if summary else None,
                "runtime_sec": summary.runtime_sec if summary else None,
                "summary_accuracy": summary.accuracy if summary else None,
                "summary_correct": summary.correct if summary else None,
                "summary_processed": summary.processed if summary else None,
                "prompt_style": summary.prompt_style if summary else None,
                "training_params": summary.training_params if summary else None,
                **meta,
            }
        )

    df_runs = pd.DataFrame(rows_run)
    df_records = pd.DataFrame(rows_rec)
    return df_runs, df_records


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_all(df_runs: pd.DataFrame, df_records: pd.DataFrame, out_dir: Path) -> dict[str, Path]:
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    import textwrap

    def finetuned_mask(df: pd.DataFrame) -> pd.Series:
        if df.empty:
            return pd.Series([], dtype=bool)
        mask = pd.Series(False, index=df.index)
        if "run_root" in df.columns:
            mask = mask | df["run_root"].astype(str).str.contains("finetuned", case=False, na=False)
        if "run_name" in df.columns:
            mask = mask | df["run_name"].astype(str).str.contains("lora", case=False, na=False)
        if "training_type" in df.columns:
            mask = mask | (df["training_type"].astype(str).str.lower() == "lora")
        return mask

    def overlay_finetuned_points(df: pd.DataFrame, *, x: str, y: str) -> None:
        mask = finetuned_mask(df)
        if mask.sum() == 0:
            return
        ft = df.loc[mask].copy()
        if "prompt_style" in ft.columns and ft["prompt_style"].notna().any():
            style_colors = {
                "base": "#ffd54f",
                "reasoned": "#80deea",
            }
            for style, grp in ft.groupby(ft["prompt_style"].astype(str).str.lower(), dropna=False):
                color = style_colors.get(style, "#c5e1a5")
                label = f"LoRA ({style})" if style and style != "nan" else "LoRA"
                plt.scatter(
                    grp[x],
                    grp[y],
                    marker="*",
                    s=320,
                    c=color,
                    edgecolors="black",
                    linewidths=1.2,
                    zorder=5,
                    label=label,
                )
        else:
            plt.scatter(
                ft[x],
                ft[y],
                marker="*",
                s=320,
                c="#ffd54f",
                edgecolors="black",
                linewidths=1.2,
                zorder=5,
                label="LoRA",
            )

    plots_dir = out_dir / "plots"
    tables_dir = out_dir / "tables"
    ensure_dir(plots_dir)
    ensure_dir(tables_dir)

    # Avoid confusing stale artifacts when re-running analysis.
    for p in plots_dir.glob("*.png"):
        try:
            p.unlink()
        except Exception:
            pass
    for p in tables_dir.glob("*.csv"):
        try:
            p.unlink()
        except Exception:
            pass

    artifacts: dict[str, Path] = {}

    df_runs.to_csv(tables_dir / "runs.csv", index=False)
    df_records.to_csv(tables_dir / "records.csv", index=False)
    artifacts["runs_csv"] = tables_dir / "runs.csv"
    artifacts["records_csv"] = tables_dir / "records.csv"

    def _parse_training_params_val(v: Any) -> dict[str, Any] | None:
        if isinstance(v, dict):
            return v
        if isinstance(v, str) and v.strip().startswith("{"):
            try:
                j = json.loads(v)
                return j if isinstance(j, dict) else None
            except Exception:
                return None
        return None

    def _few_shot_enabled_row(r: pd.Series) -> bool:
        rn = str(r.get("run_name") or "")
        # Run-name convention: "..._fs{N}pc_..." (few-shot, N examples per class).
        # Note: regex should match digits, not the literal "\d".
        if re.search(r"fs\d+pc", rn.lower()):
            return True
        tp = _parse_training_params_val(r.get("training_params"))
        fs = (tp or {}).get("few_shot") if isinstance(tp, dict) else None
        if isinstance(fs, dict):
            return bool(fs.get("enabled"))
        return False

    ft = df_runs[finetuned_mask(df_runs)]
    ft_set = set(ft["run_name"].tolist()) if not ft.empty else set()
    ft_style_by_run = (
        ft.set_index("run_name")["prompt_style"].astype(str).str.lower().to_dict() if not ft.empty else {}
    )

    def _apply_finetuned_bar_style(patch, run_name: str) -> None:
        if run_name not in ft_set:
            return
        style = ft_style_by_run.get(run_name)
        hatch = "///"
        edge = "black"
        if style == "reasoned":
            hatch = "\\\\\\"
            edge = "#006064"
        elif style == "base":
            hatch = "///"
            edge = "black"
        else:
            hatch = "xx"
            edge = "black"
        patch.set_edgecolor(edge)
        patch.set_linewidth(2.5)
        patch.set_hatch(hatch)

    # Top runs by blunt accuracy (with unknowns counted as wrong).
    top = df_runs.sort_values(["accuracy_blunt", "unknown_rate"], ascending=[False, True]).head(25)
    if not ft.empty:
        top = pd.concat([top, ft]).drop_duplicates(subset=["run_name"]).head(35)
    plt.figure(figsize=(14, 9))
    order = top["run_name"].tolist()
    ax = sns.barplot(
        data=top,
        x="accuracy_blunt",
        y="run_name",
        hue="model",
        dodge=False,
        order=order,
    )
    for patch, run_name in zip(ax.patches, order):
        _apply_finetuned_bar_style(patch, run_name)
    plt.title("Top runs by blunt accuracy (Unknown counted as wrong)")
    plt.xlabel("Accuracy")
    plt.ylabel("")
    plt.legend(loc="lower right", fontsize=8, frameon=True)
    plt.tight_layout()
    p = plots_dir / "top_runs_accuracy.png"
    plt.savefig(p, dpi=180)
    plt.close()
    artifacts["top_runs_accuracy"] = p

    # Top runs by balanced accuracy (mean recall).
    if "balanced_accuracy" in df_runs.columns and df_runs["balanced_accuracy"].notna().any():
        top_bal = df_runs.sort_values(
            ["balanced_accuracy", "unknown_rate"], ascending=[False, True]
        ).head(25)
        if not ft.empty:
            top_bal = pd.concat([top_bal, ft]).drop_duplicates(subset=["run_name"]).head(35)
        plt.figure(figsize=(14, 9))
        order = top_bal["run_name"].tolist()
        ax = sns.barplot(
            data=top_bal,
            x="balanced_accuracy",
            y="run_name",
            hue="model",
            dodge=False,
            order=order,
        )
        for patch, run_name in zip(ax.patches, order):
            _apply_finetuned_bar_style(patch, run_name)
        plt.title("Top runs by balanced accuracy (mean recall)")
        plt.xlabel("Balanced accuracy")
        plt.ylabel("")
        plt.legend(loc="lower right", fontsize=8, frameon=True)
        plt.tight_layout()
        p = plots_dir / "top_runs_balanced_accuracy.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["top_runs_balanced_accuracy"] = p

    # Top runs by macro-F1.
    if "macro_f1" in df_runs.columns and df_runs["macro_f1"].notna().any():
        top_f1 = df_runs.sort_values(["macro_f1", "unknown_rate"], ascending=[False, True]).head(25)
        if not ft.empty:
            top_f1 = pd.concat([top_f1, ft]).drop_duplicates(subset=["run_name"]).head(35)
        plt.figure(figsize=(14, 9))
        order = top_f1["run_name"].tolist()
        ax = sns.barplot(
            data=top_f1,
            x="macro_f1",
            y="run_name",
            hue="model",
            dodge=False,
            order=order,
        )
        for patch, run_name in zip(ax.patches, order):
            _apply_finetuned_bar_style(patch, run_name)
        plt.title("Top runs by macro-F1")
        plt.xlabel("Macro-F1")
        plt.ylabel("")
        plt.legend(loc="lower right", fontsize=8, frameon=True)
        plt.tight_layout()
        p = plots_dir / "top_runs_macro_f1.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["top_runs_macro_f1"] = p

    # Top runs by macro precision.
    if "macro_precision" in df_runs.columns and df_runs["macro_precision"].notna().any():
        top_p = df_runs.sort_values(["macro_precision", "unknown_rate"], ascending=[False, True]).head(25)
        if not ft.empty:
            top_p = pd.concat([top_p, ft]).drop_duplicates(subset=["run_name"]).head(35)
        plt.figure(figsize=(14, 9))
        order = top_p["run_name"].tolist()
        ax = sns.barplot(
            data=top_p,
            x="macro_precision",
            y="run_name",
            hue="model",
            dodge=False,
            order=order,
        )
        for patch, run_name in zip(ax.patches, order):
            _apply_finetuned_bar_style(patch, run_name)
        plt.title("Top runs by macro precision")
        plt.xlabel("Macro precision")
        plt.ylabel("")
        plt.legend(loc="lower right", fontsize=8, frameon=True)
        plt.tight_layout()
        p = plots_dir / "top_runs_macro_precision.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["top_runs_macro_precision"] = p

    # Unknown rate + conditional accuracy.
    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        data=df_runs,
        x="unknown_rate",
        y="accuracy_if_answered",
        hue="model",
        style="training_type",
        s=80,
    )
    overlay_finetuned_points(df_runs, x="unknown_rate", y="accuracy_if_answered")
    plt.title("Conditional accuracy vs Unknown rate")
    plt.xlabel("Unknown rate")
    plt.ylabel("Accuracy (excluding Unknown)")
    plt.legend(loc="best", fontsize=7, frameon=True)
    plt.tight_layout()
    p = plots_dir / "conditional_accuracy_vs_unknown.png"
    plt.savefig(p, dpi=180)
    plt.close()
    artifacts["conditional_accuracy_vs_unknown"] = p

    # Balanced accuracy vs blunt accuracy.
    if "balanced_accuracy" in df_runs.columns and df_runs["balanced_accuracy"].notna().any():
        plt.figure(figsize=(12, 8))
        sns.scatterplot(
            data=df_runs,
            x="accuracy_blunt",
            y="balanced_accuracy",
            hue="model",
            style="training_type",
            s=90,
            alpha=0.85,
        )
        overlay_finetuned_points(df_runs, x="accuracy_blunt", y="balanced_accuracy")
        plt.title("Balanced accuracy vs blunt accuracy")
        plt.xlabel("Blunt accuracy")
        plt.ylabel("Balanced accuracy (mean recall)")
        plt.tight_layout()
        p = plots_dir / "balanced_vs_blunt.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["balanced_vs_blunt"] = p

        plt.figure(figsize=(12, 8))
        sns.scatterplot(
            data=df_runs,
            x="unknown_rate",
            y="balanced_accuracy",
            hue="model",
            style="training_type",
            s=90,
            alpha=0.85,
        )
        overlay_finetuned_points(df_runs, x="unknown_rate", y="balanced_accuracy")
        plt.title("Balanced accuracy vs Unknown rate")
        plt.xlabel("Unknown rate")
        plt.ylabel("Balanced accuracy (mean recall)")
        plt.tight_layout()
        p = plots_dir / "balanced_accuracy_vs_unknown.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["balanced_accuracy_vs_unknown"] = p

    # Macro-F1 vs unknown rate.
    if "macro_f1" in df_runs.columns and df_runs["macro_f1"].notna().any():
        plt.figure(figsize=(12, 8))
        sns.scatterplot(
            data=df_runs,
            x="unknown_rate",
            y="macro_f1",
            hue="model",
            style="training_type",
            s=90,
            alpha=0.85,
        )
        overlay_finetuned_points(df_runs, x="unknown_rate", y="macro_f1")
        plt.title("Macro-F1 vs Unknown rate")
        plt.xlabel("Unknown rate")
        plt.ylabel("Macro-F1")
        plt.tight_layout()
        p = plots_dir / "macro_f1_vs_unknown.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["macro_f1_vs_unknown"] = p

        plt.figure(figsize=(12, 8))
        sns.scatterplot(
            data=df_runs,
            x="accuracy_blunt",
            y="macro_f1",
            hue="model",
            style="training_type",
            s=90,
            alpha=0.85,
        )
        overlay_finetuned_points(df_runs, x="accuracy_blunt", y="macro_f1")
        plt.title("Macro-F1 vs blunt accuracy")
        plt.xlabel("Blunt accuracy")
        plt.ylabel("Macro-F1")
        plt.tight_layout()
        p = plots_dir / "macro_f1_vs_blunt.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["macro_f1_vs_blunt"] = p

    # Macro precision vs Unknown/blunt accuracy.
    if "macro_precision" in df_runs.columns and df_runs["macro_precision"].notna().any():
        plt.figure(figsize=(12, 8))
        sns.scatterplot(
            data=df_runs,
            x="unknown_rate",
            y="macro_precision",
            hue="model",
            style="training_type",
            s=90,
            alpha=0.85,
        )
        overlay_finetuned_points(df_runs, x="unknown_rate", y="macro_precision")
        plt.title("Macro precision vs Unknown rate")
        plt.xlabel("Unknown rate")
        plt.ylabel("Macro precision")
        plt.tight_layout()
        p = plots_dir / "macro_precision_vs_unknown.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["macro_precision_vs_unknown"] = p

        plt.figure(figsize=(12, 8))
        sns.scatterplot(
            data=df_runs,
            x="accuracy_blunt",
            y="macro_precision",
            hue="model",
            style="training_type",
            s=90,
            alpha=0.85,
        )
        overlay_finetuned_points(df_runs, x="accuracy_blunt", y="macro_precision")
        plt.title("Macro precision vs blunt accuracy")
        plt.xlabel("Blunt accuracy")
        plt.ylabel("Macro precision")
        plt.tight_layout()
        p = plots_dir / "macro_precision_vs_blunt.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["macro_precision_vs_blunt"] = p

    # Correlation of metrics vs decoding params (across all runs).
    def _metric_vs_param(*, x: str, x_label: str, fname: str) -> None:
        metrics = [
            ("accuracy_blunt", "Blunt accuracy"),
            ("balanced_accuracy", "Balanced accuracy"),
            ("macro_precision", "Macro precision"),
            ("macro_f1", "Macro-F1"),
        ]
        available = [(c, lbl) for (c, lbl) in metrics if c in df_runs.columns and df_runs[c].notna().any()]
        if not available or x not in df_runs.columns or df_runs[x].notna().sum() < 3:
            return

        fig, axes = plt.subplots(len(available), 1, figsize=(11, 3.8 * len(available)), sharex=True)
        if len(available) == 1:
            axes = [axes]

        for ax, (y, y_label) in zip(axes, available):
            d = df_runs[[x, y]].dropna().copy()
            n = int(len(d))
            r = float(d[x].corr(d[y])) if n >= 2 else float("nan")
            slope = float(np.polyfit(d[x].to_numpy(), d[y].to_numpy(), 1)[0]) if n >= 2 else float("nan")

            plt.sca(ax)
            sns.regplot(
                data=d,
                x=x,
                y=y,
                scatter_kws={"alpha": 0.55, "s": 50, "edgecolor": "none"},
                line_kws={"color": "black", "linewidth": 2.0},
            )
            overlay_finetuned_points(df_runs, x=x, y=y)
            ax.set_title(f"{y_label} vs {x_label} (Pearson r={r:.2f}, slope={slope:.3f}, n={n})")
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.set_ylim(0.0, 1.0)

        plt.tight_layout()
        p = plots_dir / fname
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts[fname.replace('.png', '')] = p

    _metric_vs_param(x="temperature_tag", x_label="Temperature", fname="metrics_vs_temperature.png")
    _metric_vs_param(x="top_p_tag", x_label="top_p", fname="metrics_vs_top_p.png")

    # Compare performance by model "kind" (training_type) across all runs.
    def _metrics_by_training_type(fname: str) -> None:
        if df_runs.empty or "training_type" not in df_runs.columns:
            return
        metrics = [
            ("accuracy_blunt", "Blunt accuracy"),
            ("balanced_accuracy", "Balanced accuracy"),
            ("macro_precision", "Macro precision"),
            ("macro_f1", "Macro-F1"),
        ]
        available = [(c, lbl) for (c, lbl) in metrics if c in df_runs.columns and df_runs[c].notna().any()]
        if not available:
            return

        d = df_runs.copy()
        d["training_type"] = d["training_type"].fillna("Unknown").astype(str)
        order = (
            d.groupby("training_type")["accuracy_blunt"]
            .mean()
            .sort_values(ascending=False)
            .index.tolist()
            if "accuracy_blunt" in d.columns and d["accuracy_blunt"].notna().any()
            else sorted(d["training_type"].unique().tolist())
        )

        fig, axes = plt.subplots(len(available), 1, figsize=(12, 4.0 * len(available)), sharex=True)
        if len(available) == 1:
            axes = [axes]

        for ax, (y, y_label) in zip(axes, available):
            plt.sca(ax)
            sns.boxplot(data=d, x="training_type", y=y, order=order, showfliers=False)
            sns.stripplot(
                data=d,
                x="training_type",
                y=y,
                order=order,
                color="black",
                alpha=0.25,
                size=3,
                jitter=0.25,
            )
            ax.set_title(f"{y_label} by model kind (training_type)")
            ax.set_xlabel("")
            ax.set_ylabel(y_label)
            ax.set_ylim(0.0, 1.0)
            ax.tick_params(axis="x", rotation=25)

        plt.tight_layout()
        p = plots_dir / fname
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts[fname.replace('.png', '')] = p

    _metrics_by_training_type("metrics_by_training_type.png")

    # Compare performance by prompt_style (base vs reasoned) across all runs.
    def _metrics_by_prompt_style(fname: str) -> None:
        if df_runs.empty or "prompt_style" not in df_runs.columns:
            return
        metrics = [
            ("accuracy_blunt", "Blunt accuracy"),
            ("balanced_accuracy", "Balanced accuracy"),
            ("macro_precision", "Macro precision"),
            ("macro_f1", "Macro-F1"),
        ]
        available = [(c, lbl) for (c, lbl) in metrics if c in df_runs.columns and df_runs[c].notna().any()]
        if not available:
            return

        d = df_runs.copy()
        d = d[d["prompt_style"].notna()].copy()
        if d.empty:
            return
        d["prompt_style"] = d["prompt_style"].astype(str).str.lower()
        order = ["base", "reasoned"]

        fig, axes = plt.subplots(len(available), 1, figsize=(10, 3.6 * len(available)), sharex=True)
        if len(available) == 1:
            axes = [axes]
        for ax, (y, y_label) in zip(axes, available):
            plt.sca(ax)
            sns.boxplot(data=d, x="prompt_style", y=y, order=order, showfliers=False)
            sns.stripplot(
                data=d,
                x="prompt_style",
                y=y,
                order=order,
                color="black",
                alpha=0.3,
                size=3,
                jitter=0.18,
            )
            ax.set_title(f"{y_label} by prompt_style")
            ax.set_xlabel("")
            ax.set_ylabel(y_label)
            ax.set_ylim(0.0, 1.0)

        plt.tight_layout()
        p = plots_dir / fname
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts[fname.replace('.png', '')] = p

    _metrics_by_prompt_style("metrics_by_prompt_style.png")

    # Within LoRA runs, compare prompt_style (base vs reasoned).
    def _metrics_by_lora_prompt_style(fname: str) -> None:
        if df_runs.empty or "prompt_style" not in df_runs.columns:
            return
        ft = df_runs[finetuned_mask(df_runs)].copy()
        if ft.empty:
            return
        ft = ft[ft["prompt_style"].notna()].copy()
        if ft.empty:
            return
        ft["prompt_style"] = ft["prompt_style"].astype(str).str.lower()
        metrics = [
            ("accuracy_blunt", "Blunt accuracy"),
            ("balanced_accuracy", "Balanced accuracy"),
            ("macro_precision", "Macro precision"),
            ("macro_f1", "Macro-F1"),
        ]
        available = [(c, lbl) for (c, lbl) in metrics if c in ft.columns and ft[c].notna().any()]
        if not available:
            return

        fig, axes = plt.subplots(len(available), 1, figsize=(10, 3.6 * len(available)), sharex=True)
        if len(available) == 1:
            axes = [axes]
        order = ["base", "reasoned"]
        for ax, (y, y_label) in zip(axes, available):
            plt.sca(ax)
            sns.boxplot(data=ft, x="prompt_style", y=y, order=order, showfliers=False)
            sns.stripplot(
                data=ft,
                x="prompt_style",
                y=y,
                order=order,
                color="black",
                alpha=0.35,
                size=4,
                jitter=0.18,
            )
            ax.set_title(f"LoRA: {y_label} by prompt_style")
            ax.set_xlabel("")
            ax.set_ylabel(y_label)
            ax.set_ylim(0.0, 1.0)

        plt.tight_layout()
        p = plots_dir / fname
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts[fname.replace('.png', '')] = p

    _metrics_by_lora_prompt_style("lora_metrics_by_prompt_style.png")

    # Compare decoding-time few-shot prompting vs no few-shot (across all runs).
    def _metrics_by_few_shot(fname: str) -> None:
        if df_runs.empty:
            return
        metrics = [
            ("accuracy_blunt", "Blunt accuracy"),
            ("balanced_accuracy", "Balanced accuracy"),
            ("macro_precision", "Macro precision"),
            ("macro_f1", "Macro-F1"),
        ]
        available = [(c, lbl) for (c, lbl) in metrics if c in df_runs.columns and df_runs[c].notna().any()]
        if not available:
            return
        # Only compare few-shot vs zero-shot within the same model + prompt_style + decoding config.
        # This avoids pooling across different models (misleading if distributions differ).
        match_cols = [
            "model",
            "prompt_style",
            "training_type",
            "temperature_tag",
            "top_p_tag",
            "max_tokens_tag",
        ]

        d_all = df_runs.copy()
        d_all["few_shot"] = d_all.apply(_few_shot_enabled_row, axis=1)
        if d_all["few_shot"].nunique() < 2:
            return

        def _best_per_bucket(d: pd.DataFrame, *, metric: str) -> pd.DataFrame:
            dd = d.copy()
            dd = dd[dd[metric].notna()].copy()
            if dd.empty:
                return pd.DataFrame()
            dd["unknown_rate_sort"] = dd.get("unknown_rate", 0.0)
            dd = (
                dd.sort_values([metric, "unknown_rate_sort"], ascending=[False, True])
                .groupby(match_cols + ["few_shot"], dropna=False)
                .head(1)
                .copy()
            )
            return dd

        fig, axes = plt.subplots(len(available), 1, figsize=(10.5, 3.8 * len(available)))
        if len(available) == 1:
            axes = [axes]

        for ax, (metric, metric_label) in zip(axes, available):
            dd = _best_per_bucket(d_all, metric=metric)
            if dd.empty:
                ax.axis("off")
                ax.text(0.5, 0.5, f"No data for {metric_label}", ha="center", va="center", transform=ax.transAxes)
                continue

            # Pivot to matched pairs (same model/config, different few_shot flag).
            piv = (
                dd.pivot_table(index=match_cols, columns="few_shot", values=metric, aggfunc="first")
                .reset_index()
                .rename(columns={False: "zeroshot", True: "fewshot"})
            )
            piv = piv.dropna(subset=["zeroshot", "fewshot"]).copy()
            if piv.empty:
                ax.axis("off")
                ax.text(
                    0.5,
                    0.5,
                    f"No matched zero-shot vs few-shot pairs for {metric_label}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                continue

            # Scatter: each point is a matched pair (same model/config); diagonal is "no change".
            sns.scatterplot(
                data=piv,
                x="zeroshot",
                y="fewshot",
                hue="model",
                style="training_type",
                s=90,
                ax=ax,
            )
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, alpha=0.7)
            ax.set_title(f"{metric_label}: zero-shot vs few-shot (matched by model + config), n={len(piv)}")
            ax.set_xlabel("Zero-shot")
            ax.set_ylabel("Few-shot")
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=True, title="")

        plt.tight_layout()
        p = plots_dir / fname
        plt.savefig(p, dpi=180, bbox_inches="tight")
        plt.close()
        artifacts[fname.replace(".png", "")] = p

    _metrics_by_few_shot("metrics_by_few_shot.png")

    # Paired comparisons: same (model, prompt_style) under different regimes.
    def _paired_best_values(
        df: pd.DataFrame,
        *,
        metric: str,
        bucket_fn,
    ) -> pd.DataFrame:
        if df.empty or metric not in df.columns or df[metric].notna().sum() == 0:
            return pd.DataFrame()
        d = df.copy()
        d = d[d[metric].notna()].copy()
        if d.empty:
            return pd.DataFrame()
        d["bucket"] = d.apply(bucket_fn, axis=1)
        d = d[d["bucket"].notna()].copy()
        if d.empty:
            return pd.DataFrame()
        d["series"] = (
            d["model"].astype(str)
            + " ("
            + d.get("prompt_style", pd.Series(["n/a"] * len(d))).astype(str)
            + ")"
        )
        d["unknown_rate_sort"] = d.get("unknown_rate", 0.0)
        best = (
            d.sort_values([metric, "unknown_rate_sort"], ascending=[False, True])
            .groupby(["series", "bucket"], dropna=False)
            .head(1)
            .copy()
        )
        return best[["series", "bucket", metric]]

    def _paired_plot(
        df: pd.DataFrame,
        *,
        buckets: list[str],
        x_labels: list[str],
        metrics: list[tuple[str, str]],
        title: str,
        fname: str,
        bucket_fn,
    ) -> None:
        if df.empty:
            return

        series_to_color: dict[str, Any] = {}
        palette = sns.color_palette("tab10")

        available = [(m, lbl) for (m, lbl) in metrics if m in df.columns and df[m].notna().any()]
        if not available:
            return

        fig, axes = plt.subplots(len(available), 1, figsize=(11, 3.6 * len(available)), sharex=True)
        if len(available) == 1:
            axes = [axes]

        for ax, (metric, metric_label) in zip(axes, available):
            best = _paired_best_values(df, metric=metric, bucket_fn=bucket_fn)
            if best.empty:
                ax.axis("off")
                ax.text(
                    0.5,
                    0.5,
                    f"No paired data for {metric_label}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                continue

            keep = (
                best.groupby("series")["bucket"]
                .apply(lambda s: set(s.tolist()))
                .reset_index(name="buckets")
            )
            keep = keep[keep["buckets"].apply(lambda s: set(buckets).issubset(s))]
            if keep.empty:
                ax.axis("off")
                continue

            best = best.merge(keep[["series"]], on="series", how="inner")
            best["bucket"] = pd.Categorical(best["bucket"], categories=buckets, ordered=True)
            best = best.sort_values(["series", "bucket"])

            plt.sca(ax)
            ax.set_title(f"{metric_label} ({title})")
            ax.set_ylabel(metric_label)
            ax.set_ylim(0.0, 1.0)

            for i, series in enumerate(sorted(best["series"].unique().tolist())):
                series_df = best[best["series"] == series].sort_values("bucket")
                if len(series_df) != len(buckets):
                    continue
                if series not in series_to_color:
                    series_to_color[series] = palette[len(series_to_color) % len(palette)]
                color = series_to_color[series]
                xs = list(range(len(buckets)))
                ys = series_df[metric].to_numpy()
                ax.plot(xs, ys, color=color, linewidth=2.0, alpha=0.85)
                ax.scatter(xs, ys, color=color, s=60, edgecolors="black", linewidths=0.6, zorder=3)

            ax.set_xticks(list(range(len(buckets))))
            ax.set_xticklabels(x_labels)

        if not series_to_color:
            # Avoid saving a blank image; make it explicit that no pairs were available.
            if isinstance(axes, list):
                axes0 = axes[0]
            elif hasattr(axes, "flat"):
                axes0 = axes.flat[0]
            else:
                axes0 = axes
            axes0.axis("off")
            axes0.text(
                0.5,
                0.5,
                f"No paired series found ({fname})",
                ha="center",
                va="center",
                transform=axes0.transAxes,
            )

        if series_to_color:
            handles = [
                plt.Line2D([0], [0], color=c, marker="o", linewidth=2.0, markersize=6, label=s)
                for s, c in series_to_color.items()
            ]
            fig.legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=True)
            fig.subplots_adjust(right=0.78)

        plt.tight_layout()
        p = plots_dir / fname
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts[fname.replace(".png", "")] = p

    metrics = [
        ("accuracy_blunt", "Blunt accuracy"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("macro_precision", "Macro precision"),
        ("macro_f1", "Macro-F1"),
    ]

    # Non-LoRA vs LoRA (zero-shot only).
    def _bucket_nonlora_vs_lora(r: pd.Series) -> str | None:
        if _few_shot_enabled_row(r):
            return None
        tt = str(r.get("training_type") or "")
        if tt.lower() == "lora":
            return "lora"
        return "nonlora"

    _paired_plot(
        df_runs,
        buckets=["nonlora", "lora"],
        x_labels=["Non-LoRA", "LoRA"],
        metrics=metrics,
        title="best run per bucket (zero-shot)",
        fname="paired_nonlora_vs_lora.png",
        bucket_fn=_bucket_nonlora_vs_lora,
    )

    # Few-shot vs zero-shot (non-LoRA only).
    def _bucket_zeroshot_vs_fewshot(r: pd.Series) -> str | None:
        tt = str(r.get("training_type") or "")
        if tt.lower() == "lora":
            return None
        return "fewshot" if _few_shot_enabled_row(r) else "zeroshot"

    _paired_plot(
        df_runs,
        buckets=["zeroshot", "fewshot"],
        x_labels=["Zero-shot", "Few-shot"],
        metrics=metrics,
        title="best run per bucket (non-LoRA)",
        fname="paired_zeroshot_vs_fewshot.png",
        bucket_fn=_bucket_zeroshot_vs_fewshot,
    )

    # Few-shot vs zero-shot within LoRA only.
    def _bucket_lora_zeroshot_vs_fewshot(r: pd.Series) -> str | None:
        tt = str(r.get("training_type") or "")
        if tt.lower() != "lora":
            return None
        return "fewshot" if _few_shot_enabled_row(r) else "zeroshot"

    _paired_plot(
        df_runs,
        buckets=["zeroshot", "fewshot"],
        x_labels=["Zero-shot", "Few-shot"],
        metrics=metrics,
        title="best run per bucket (LoRA)",
        fname="paired_lora_zeroshot_vs_fewshot.png",
        bucket_fn=_bucket_lora_zeroshot_vs_fewshot,
    )

    # Cost vs accuracy (estimated via tokenization).
    df_cost = df_runs.dropna(subset=["cost_est_usd"]).copy()
    if not df_cost.empty:
        df_cost["polar_miss_rate"] = df_cost["polar_miss"] / df_cost["processed"]
        df_cost["slight_miss_rate"] = df_cost["slight_miss"] / df_cost["processed"]

        plt.figure(figsize=(12, 8))
        sns.scatterplot(
            data=df_cost,
            x="cost_per_1k_examples_usd",
            y="accuracy_blunt",
            hue="model",
            style="training_type",
            s=90,
        )
        overlay_finetuned_points(df_cost, x="cost_per_1k_examples_usd", y="accuracy_blunt")
        plt.title("Accuracy vs estimated cost per 1k examples")
        plt.xlabel("Estimated $ / 1k examples")
        plt.ylabel("Blunt accuracy")
        plt.tight_layout()
        p = plots_dir / "accuracy_vs_cost.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["accuracy_vs_cost"] = p

        # Macro-F1 vs cost (+ Pareto).
        if "macro_f1" in df_cost.columns and df_cost["macro_f1"].notna().any():
            plt.figure(figsize=(12, 8))
            sns.scatterplot(
                data=df_cost,
                x="cost_per_1k_examples_usd",
                y="macro_f1",
                hue="model",
                style="training_type",
                s=90,
            )
            overlay_finetuned_points(df_cost, x="cost_per_1k_examples_usd", y="macro_f1")
            plt.title("Macro-F1 vs estimated cost per 1k examples")
            plt.xlabel("Estimated $ / 1k examples")
            plt.ylabel("Macro-F1")
            plt.tight_layout()
            p = plots_dir / "macro_f1_vs_cost.png"
            plt.savefig(p, dpi=180)
            plt.close()
            artifacts["macro_f1_vs_cost"] = p

            frontier = (
                df_cost.sort_values(
                    ["cost_per_1k_examples_usd", "macro_f1"], ascending=[True, False]
                )
                .dropna(subset=["cost_per_1k_examples_usd"])
                .copy()
            )
            best = -1.0
            keep = []
            for _, r in frontier.iterrows():
                f1 = float(r["macro_f1"])
                if f1 > best:
                    keep.append(r)
                    best = f1
            df_frontier = pd.DataFrame(keep)
            if not df_frontier.empty:
                plt.figure(figsize=(12, 8))
                sns.scatterplot(
                    data=df_cost,
                    x="cost_per_1k_examples_usd",
                    y="macro_f1",
                    hue="model",
                    style="training_type",
                    s=90,
                    alpha=0.55,
                )
                overlay_finetuned_points(df_cost, x="cost_per_1k_examples_usd", y="macro_f1")
                plt.plot(
                    df_frontier["cost_per_1k_examples_usd"],
                    df_frontier["macro_f1"],
                    color="black",
                    linewidth=2,
                    label="Pareto frontier",
                )
                plt.title("Pareto frontier: macro-F1 vs estimated cost per 1k examples")
                plt.xlabel("Estimated $ / 1k examples")
                plt.ylabel("Macro-F1")
                plt.legend(loc="best", fontsize=7, frameon=True)
                plt.tight_layout()
                p = plots_dir / "pareto_macro_f1_vs_cost.png"
                plt.savefig(p, dpi=180)
                plt.close()
                artifacts["pareto_macro_f1_vs_cost"] = p

        # Macro precision cost tradeoff + Pareto frontier.
        if "macro_precision" in df_cost.columns and df_cost["macro_precision"].notna().any():
            plt.figure(figsize=(12, 8))
            sns.scatterplot(
                data=df_cost,
                x="cost_per_1k_examples_usd",
                y="macro_precision",
                hue="model",
                style="training_type",
                s=90,
            )
            overlay_finetuned_points(df_cost, x="cost_per_1k_examples_usd", y="macro_precision")
            plt.title("Macro precision vs estimated cost per 1k examples")
            plt.xlabel("Estimated $ / 1k examples")
            plt.ylabel("Macro precision")
            plt.tight_layout()
            p = plots_dir / "macro_precision_vs_cost.png"
            plt.savefig(p, dpi=180)
            plt.close()
            artifacts["macro_precision_vs_cost"] = p

            frontier = (
                df_cost.sort_values(
                    ["cost_per_1k_examples_usd", "macro_precision"], ascending=[True, False]
                )
                .dropna(subset=["cost_per_1k_examples_usd"])
                .copy()
            )
            best = -1.0
            keep = []
            for _, r in frontier.iterrows():
                mp = float(r["macro_precision"])
                if mp > best:
                    keep.append(r)
                    best = mp
            df_frontier = pd.DataFrame(keep)
            if not df_frontier.empty:
                plt.figure(figsize=(12, 8))
                sns.scatterplot(
                    data=df_cost,
                    x="cost_per_1k_examples_usd",
                    y="macro_precision",
                    hue="model",
                    style="training_type",
                    s=90,
                    alpha=0.55,
                )
                overlay_finetuned_points(df_cost, x="cost_per_1k_examples_usd", y="macro_precision")
                plt.plot(
                    df_frontier["cost_per_1k_examples_usd"],
                    df_frontier["macro_precision"],
                    color="black",
                    linewidth=2,
                    label="Pareto frontier",
                )
                plt.title("Pareto frontier: macro precision vs estimated cost per 1k examples")
                plt.xlabel("Estimated $ / 1k examples")
                plt.ylabel("Macro precision")
                plt.legend(loc="best", fontsize=7, frameon=True)
                plt.tight_layout()
                p = plots_dir / "pareto_macro_precision_vs_cost.png"
                plt.savefig(p, dpi=180)
                plt.close()
                artifacts["pareto_macro_precision_vs_cost"] = p

        # Pareto frontier: highest accuracy for a given cost.
        frontier = (
            df_cost.sort_values(["cost_per_1k_examples_usd", "accuracy_blunt"], ascending=[True, False])
            .dropna(subset=["cost_per_1k_examples_usd"])
            .copy()
        )
        best = -1.0
        keep = []
        for _, r in frontier.iterrows():
            acc = float(r["accuracy_blunt"])
            if acc > best:
                keep.append(r)
                best = acc
        df_frontier = pd.DataFrame(keep)
        if not df_frontier.empty:
            plt.figure(figsize=(12, 8))
            sns.scatterplot(
                data=df_cost,
                x="cost_per_1k_examples_usd",
                y="accuracy_blunt",
                hue="model",
                style="training_type",
                s=90,
                alpha=0.55,
            )
            overlay_finetuned_points(df_cost, x="cost_per_1k_examples_usd", y="accuracy_blunt")
            plt.plot(
                df_frontier["cost_per_1k_examples_usd"],
                df_frontier["accuracy_blunt"],
                color="black",
                linewidth=2,
                label="Pareto frontier",
            )
            plt.title("Pareto frontier: accuracy vs estimated cost per 1k examples")
            plt.xlabel("Estimated $ / 1k examples")
            plt.ylabel("Blunt accuracy")
            plt.legend(loc="best", fontsize=7, frameon=True)
            plt.tight_layout()
            p = plots_dir / "pareto_accuracy_vs_cost.png"
            plt.savefig(p, dpi=180)
            plt.close()
            artifacts["pareto_accuracy_vs_cost"] = p

        # Balanced accuracy cost tradeoff + Pareto frontier.
        if "balanced_accuracy" in df_cost.columns and df_cost["balanced_accuracy"].notna().any():
            plt.figure(figsize=(12, 8))
            sns.scatterplot(
                data=df_cost,
                x="cost_per_1k_examples_usd",
                y="balanced_accuracy",
                hue="model",
                style="training_type",
                s=90,
            )
            overlay_finetuned_points(df_cost, x="cost_per_1k_examples_usd", y="balanced_accuracy")
            plt.title("Balanced accuracy vs estimated cost per 1k examples")
            plt.xlabel("Estimated $ / 1k examples")
            plt.ylabel("Balanced accuracy (mean recall)")
            plt.tight_layout()
            p = plots_dir / "balanced_accuracy_vs_cost.png"
            plt.savefig(p, dpi=180)
            plt.close()
            artifacts["balanced_accuracy_vs_cost"] = p

            frontier = (
                df_cost.sort_values(
                    ["cost_per_1k_examples_usd", "balanced_accuracy"], ascending=[True, False]
                )
                .dropna(subset=["cost_per_1k_examples_usd"])
                .copy()
            )
            best = -1.0
            keep = []
            for _, r in frontier.iterrows():
                acc = float(r["balanced_accuracy"])
                if acc > best:
                    keep.append(r)
                    best = acc
            df_frontier = pd.DataFrame(keep)
            if not df_frontier.empty:
                plt.figure(figsize=(12, 8))
                sns.scatterplot(
                    data=df_cost,
                    x="cost_per_1k_examples_usd",
                    y="balanced_accuracy",
                    hue="model",
                    style="training_type",
                    s=90,
                    alpha=0.55,
                )
                overlay_finetuned_points(df_cost, x="cost_per_1k_examples_usd", y="balanced_accuracy")
                plt.plot(
                    df_frontier["cost_per_1k_examples_usd"],
                    df_frontier["balanced_accuracy"],
                    color="black",
                    linewidth=2,
                    label="Pareto frontier",
                )
                plt.title("Pareto frontier: balanced accuracy vs estimated cost per 1k examples")
                plt.xlabel("Estimated $ / 1k examples")
                plt.ylabel("Balanced accuracy (mean recall)")
                plt.legend(loc="best", fontsize=7, frameon=True)
                plt.tight_layout()
                p = plots_dir / "pareto_balanced_accuracy_vs_cost.png"
                plt.savefig(p, dpi=180)
                plt.close()
                artifacts["pareto_balanced_accuracy_vs_cost"] = p

        # Error severity tradeoff.
        plt.figure(figsize=(12, 8))
        sns.scatterplot(
            data=df_cost,
            x="polar_miss_rate",
            y="slight_miss_rate",
            hue="model",
            style="training_type",
            size="unknown_rate",
            sizes=(40, 220),
            alpha=0.8,
        )
        overlay_finetuned_points(df_cost, x="polar_miss_rate", y="slight_miss_rate")
        plt.title("Error profile: polar miss vs slight miss (size=Unknown rate)")
        plt.xlabel("Polar miss rate")
        plt.ylabel("Slight miss rate")
        plt.tight_layout()
        p = plots_dir / "error_profile.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["error_profile"] = p

    # Error composition: correct / polar / slight / unknown (best run per model).
    best_per_model = (
        df_runs.sort_values(["accuracy_blunt", "unknown_rate"], ascending=[False, True])
        .groupby(["model", "training_type"], dropna=False)
        .head(1)
        .copy()
    )
    if not best_per_model.empty:
        long = []
        for _, r in best_per_model.iterrows():
            processed = float(r["processed"])
            long.extend(
                [
                    {"label": "Correct", "rate": r["correct"] / processed, "run": r["run_name"], "model": r["model"]},
                    {"label": "Polar miss", "rate": r["polar_miss"] / processed, "run": r["run_name"], "model": r["model"]},
                    {"label": "Slight miss", "rate": r["slight_miss"] / processed, "run": r["run_name"], "model": r["model"]},
                    {"label": "Unknown", "rate": r["unknown"] / processed, "run": r["run_name"], "model": r["model"]},
                ]
            )
        df_long = pd.DataFrame(long)
        order = best_per_model["run_name"].tolist()
        plt.figure(figsize=(14, 8))
        ax = sns.barplot(data=df_long, x="rate", y="run", hue="label", order=order)
        if ft_set:
            ytick_labels = [t.get_text() for t in ax.get_yticklabels()]
            for patch in ax.patches:
                center = patch.get_y() + patch.get_height() / 2
                idx = int(round(center))
                if 0 <= idx < len(ytick_labels) and ytick_labels[idx] in ft_set:
                    patch.set_edgecolor("black")
                    patch.set_linewidth(1.6)
                    patch.set_hatch("///")
        plt.title("Best run per (model, training_type): error composition")
        plt.xlabel("Rate")
        plt.ylabel("")
        plt.legend(loc="lower right", frameon=True)
        plt.tight_layout()
        p = plots_dir / "best_runs_error_composition.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts["best_runs_error_composition"] = p

    # Confusion matrices for best run per model (combined training types separately).
    for _, run_row in best_per_model.iterrows():
        run_name = run_row["run_name"]
        subset = df_records[df_records["run_name"] == run_name].copy()
        if subset.empty:
            continue
        # Exclude Unknown/invalid from confusion.
        subset = subset[subset["predicted_label"].isin(ALLOWED_LABELS)]
        if subset.empty:
            continue
        cm = (
            subset.pivot_table(
                index="gold_label",
                columns="predicted_label",
                values="dataset_index",
                aggfunc="count",
                fill_value=0,
            )
            .reindex(index=list(ALLOWED_LABELS), columns=list(ALLOWED_LABELS), fill_value=0)
        )
        plt.figure(figsize=(6.5, 5.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion matrix (excluding Unknown)\n{run_name}")
        plt.xlabel("Predicted")
        plt.ylabel("Gold")
        plt.tight_layout()
        p = plots_dir / f"confusion_{sanitize_filename(run_name)}.png"
        plt.savefig(p, dpi=180)
        plt.close()
        artifacts[f"confusion_{run_name}"] = p

    # Temperature/top_p heatmaps per model (blunt accuracy).
    for (model, training_type), grp in df_runs.groupby(["model", "training_type"], dropna=False):
        if grp["temperature_tag"].isna().all() or grp["top_p_tag"].isna().all():
            continue
        for max_tokens_tag, grp2 in grp.groupby("max_tokens_tag", dropna=False):
            if grp2.empty or pd.isna(max_tokens_tag):
                continue
            pivot = grp2.pivot_table(
                index="temperature_tag",
                columns="top_p_tag",
                values="accuracy_blunt",
                aggfunc="mean",
            ).sort_index().sort_index(axis=1)
            if pivot.empty:
                continue
            plt.figure(figsize=(7.5, 5.5))
            sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", vmin=0.0, vmax=1.0)
            title = f"Accuracy heatmap: {model} | {training_type} | max_tokens={int(max_tokens_tag)}"
            plt.title(textwrap.fill(title, width=70), fontsize=9)
            plt.xlabel("top_p")
            plt.ylabel("temperature")
            plt.tight_layout()
            p = plots_dir / f"heatmap_acc_{sanitize_filename(model)}_{sanitize_filename(str(training_type))}_m{int(max_tokens_tag)}.png"
            plt.savefig(p, dpi=180)
            plt.close()
            artifacts[str(p.name)] = p

            if "balanced_accuracy" in grp2.columns and grp2["balanced_accuracy"].notna().any():
                pivot = grp2.pivot_table(
                    index="temperature_tag",
                    columns="top_p_tag",
                    values="balanced_accuracy",
                    aggfunc="mean",
                ).sort_index().sort_index(axis=1)
                if pivot.empty:
                    continue
                plt.figure(figsize=(7.5, 5.5))
                sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", vmin=0.0, vmax=1.0)
                title = f"Balanced accuracy heatmap: {model} | {training_type} | max_tokens={int(max_tokens_tag)}"
                plt.title(textwrap.fill(title, width=70), fontsize=9)
                plt.xlabel("top_p")
                plt.ylabel("temperature")
                plt.tight_layout()
                p = plots_dir / f"heatmap_balAcc_{sanitize_filename(model)}_{sanitize_filename(str(training_type))}_m{int(max_tokens_tag)}.png"
                plt.savefig(p, dpi=180)
                plt.close()
                artifacts[str(p.name)] = p

            if "macro_f1" in grp2.columns and grp2["macro_f1"].notna().any():
                pivot = grp2.pivot_table(
                    index="temperature_tag",
                    columns="top_p_tag",
                    values="macro_f1",
                    aggfunc="mean",
                ).sort_index().sort_index(axis=1)
                if pivot.empty:
                    continue
                plt.figure(figsize=(7.5, 5.5))
                sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", vmin=0.0, vmax=1.0)
                title = f"Macro-F1 heatmap: {model} | {training_type} | max_tokens={int(max_tokens_tag)}"
                plt.title(textwrap.fill(title, width=70), fontsize=9)
                plt.xlabel("top_p")
                plt.ylabel("temperature")
                plt.tight_layout()
                p = plots_dir / f"heatmap_macroF1_{sanitize_filename(model)}_{sanitize_filename(str(training_type))}_m{int(max_tokens_tag)}.png"
                plt.savefig(p, dpi=180)
                plt.close()
                artifacts[str(p.name)] = p

    return artifacts


def write_report(
    df_runs: pd.DataFrame,
    df_records: pd.DataFrame,
    out_dir: Path,
    artifacts: dict[str, Path],
    *,
    task_index: int | None = None,
) -> Path:
    report_path = out_dir / "report.md"

    def fmt_pct(x: float | None) -> str:
        if x is None or (isinstance(x, float) and (math.isnan(x))):
            return "n/a"
        return f"{x*100:.2f}%"

    def fmt_money(x: float | None) -> str:
        if x is None or (isinstance(x, float) and (math.isnan(x))):
            return "n/a"
        return f"${x:,.4f}"

    lines: list[str] = []
    title = "Tinker runs: model performance analysis"
    if task_index is not None:
        title += f" (task {task_index})"
    lines.append(f"# {title}\n")
    lines.append("This report is generated by `analysis/analyze_tinker_runs.py`.\n")
    lines.append("## Data scanned\n")
    lines.append(f"- Runs: {len(df_runs)}\n")
    lines.append(f"- Records: {len(df_records)}\n")
    lines.append(f"- Labels: {', '.join(ALLOWED_LABELS)} (+ `{UNKNOWN_LABEL}`)\n")
    if task_index is not None:
        lines.append(f"- Task index: {task_index}\n")
    elif "task_index" in df_runs.columns and df_runs["task_index"].notna().any():
        tasks = sorted([int(x) for x in df_runs["task_index"].dropna().unique()])
        lines.append(f"- Task indices included: {', '.join(map(str, tasks))}\n")

    lines.append("\n## Folder structure (as observed)\n")
    lines.append("- Each `tinker_runs_*` folder contains:\n")
    lines.append("  - `task_<N>_summary.json` (or `task_<N>_summary_*.json`): aggregate metrics & sampling params per run\n")
    lines.append("  - `<run_name>.summary.json` (optional): per-run summary (used by some fine-tune helpers)\n")
    lines.append("  - `*.task<N>.jsonl`: per-example records (prompt, raw model output, predicted & gold labels)\n")
    lines.append("- Run filenames embed config: `..._tXX_pYY_mZZ.taskN.jsonl` -> temperature=`XX/10`, top_p=`YY/10`, max_tokens=`ZZ`\n")

    lines.append("\n## Tables\n")
    for key in ["runs_csv", "records_csv"]:
        if key in artifacts:
            rel = artifacts[key].relative_to(out_dir)
            lines.append(f"- `{rel.as_posix()}`\n")

    lines.append("\n## Key definitions\n")
    lines.append("- **Blunt accuracy**: `correct / processed` (treats `Unknown` as wrong)\n")
    lines.append("- **Conditional accuracy**: `correct / answered` where `answered = processed - Unknown`\n")
    lines.append("- **Balanced accuracy**: mean per-class recall over the 3 labels (helps with class imbalance)\n")
    lines.append("- **Polar miss**: `Clear Reply <-> Clear Non-Reply`\n")
    lines.append("- **Slight miss**: any `Ambivalent <-> (Clear Reply|Clear Non-Reply)` mismatch\n")
    lines.append("- **Cost**: estimated from prompt+completion tokenization (tiktoken `cl100k_base`) using your provided per-1M token prices\n")

    lines.append("\n## Class distribution (gold labels)\n")
    gold_counts = df_records["gold_label"].value_counts().to_dict() if not df_records.empty else {}
    total_gold = int(sum(gold_counts.values())) if gold_counts else 0
    for lbl in ALLOWED_LABELS:
        c = int(gold_counts.get(lbl, 0))
        pct = (c / total_gold) if total_gold else 0.0
        lines.append(f"- {lbl}: {c} ({fmt_pct(pct)})\n")
    if total_gold:
        majority_lbl = max(ALLOWED_LABELS, key=lambda l: gold_counts.get(l, 0))
        majority_acc = (gold_counts.get(majority_lbl, 0) / total_gold) if total_gold else 0.0
        lines.append(f"- Majority-class baseline: always predict `{majority_lbl}` -> acc={fmt_pct(majority_acc)}\n")

    # Fine-tuned runs (e.g., LoRA) summary.
    if not df_runs.empty:
        ft_mask = pd.Series(False, index=df_runs.index)
        if "run_root" in df_runs.columns:
            ft_mask = ft_mask | df_runs["run_root"].astype(str).str.contains("finetuned", case=False, na=False)
        ft_mask = ft_mask | df_runs["run_name"].astype(str).str.contains("lora", case=False, na=False)
        if "training_type" in df_runs.columns:
            ft_mask = ft_mask | (df_runs["training_type"].astype(str).str.lower() == "lora")

        ft_runs = df_runs[ft_mask].copy()
        lines.append("\n## Fine-tuned runs\n")
        if ft_runs.empty:
            lines.append("- none detected\n")
        else:
            lines.append("- Plots highlight fine-tuned runs with a star marker (scatter) or hatched bars (top-N).\n")
            ft_runs = ft_runs.sort_values(["accuracy_blunt", "macro_f1"], ascending=[False, False])
            for _, r in ft_runs.iterrows():
                lines.append(
                    f"- `{r['run_name']}` | {r['model']} | acc={fmt_pct(r.get('accuracy_blunt'))} | balAcc={fmt_pct(r.get('balanced_accuracy'))} | macroF1={fmt_pct(r.get('macro_f1'))} | unk={fmt_pct(r.get('unknown_rate'))}\n"
                )
                # Compare to best non-finetuned run for the same model, preferably same t/p/m.
                same_model = df_runs[(df_runs["model"] == r["model"]) & (~ft_mask)]
                if not same_model.empty:
                    same_cfg = same_model[
                        (same_model["temperature_tag"] == r.get("temperature_tag"))
                        & (same_model["top_p_tag"] == r.get("top_p_tag"))
                        & (same_model["max_tokens_tag"] == r.get("max_tokens_tag"))
                    ]
                    cand = same_cfg if not same_cfg.empty else same_model
                    b = cand.sort_values(["accuracy_blunt", "macro_f1"], ascending=[False, False]).head(1).iloc[0]
                    da = (r.get("accuracy_blunt") - b.get("accuracy_blunt")) if (r.get("accuracy_blunt") is not None and b.get("accuracy_blunt") is not None) else None
                    df1 = (r.get("macro_f1") - b.get("macro_f1")) if (r.get("macro_f1") is not None and b.get("macro_f1") is not None) else None
                    dba = (r.get("balanced_accuracy") - b.get("balanced_accuracy")) if (r.get("balanced_accuracy") is not None and b.get("balanced_accuracy") is not None) else None
                    lines.append(
                        f"  - baseline: `{b['run_name']}` | acc={fmt_pct(b.get('accuracy_blunt'))} | balAcc={fmt_pct(b.get('balanced_accuracy'))} | macroF1={fmt_pct(b.get('macro_f1'))} | Δacc={fmt_pct(da) if da is not None else 'n/a'} | ΔbalAcc={fmt_pct(dba) if dba is not None else 'n/a'} | ΔmacroF1={fmt_pct(df1) if df1 is not None else 'n/a'}\n"
                    )
    lines.append("\n## Top runs (blunt accuracy)\n")
    top = df_runs.sort_values(["accuracy_blunt", "unknown_rate"], ascending=[False, True]).head(15)
    for _, r in top.iterrows():
        lines.append(
            f"- `{r['run_name']}` | {r['model']} | acc={fmt_pct(r['accuracy_blunt'])} | balAcc={fmt_pct(r.get('balanced_accuracy'))} | macroF1={fmt_pct(r.get('macro_f1'))} | unk={fmt_pct(r['unknown_rate'])} | $/1k={fmt_money(r.get('cost_per_1k_examples_usd'))}\n"
        )

    lines.append("\n## Top runs (balanced accuracy)\n")
    top_bal = df_runs.sort_values(["balanced_accuracy", "accuracy_blunt"], ascending=[False, False]).head(15)
    for _, r in top_bal.iterrows():
        lines.append(
            f"- `{r['run_name']}` | {r['model']} | balAcc={fmt_pct(r.get('balanced_accuracy'))} | acc={fmt_pct(r['accuracy_blunt'])} | macroF1={fmt_pct(r.get('macro_f1'))} | unk={fmt_pct(r['unknown_rate'])}\n"
        )

    lines.append("\n## Top runs (macro-F1)\n")
    top_f1 = df_runs.sort_values(["macro_f1", "accuracy_blunt"], ascending=[False, False]).head(15)
    for _, r in top_f1.iterrows():
        lines.append(
            f"- `{r['run_name']}` | {r['model']} | macroF1={fmt_pct(r.get('macro_f1'))} | acc={fmt_pct(r['accuracy_blunt'])} | unk={fmt_pct(r['unknown_rate'])}\n"
        )

    lines.append("\n## Top runs (conditional accuracy; coverage>=95%)\n")
    df_cov = df_runs.copy()
    df_cov["coverage"] = 1.0 - df_cov["unknown_rate"]
    cand = df_cov[(df_cov["coverage"] >= 0.95) & (df_cov["accuracy_if_answered"].notna())].copy()
    cand = cand.sort_values(["accuracy_if_answered", "accuracy_blunt"], ascending=[False, False]).head(15)
    if cand.empty:
        lines.append("- n/a (no runs met the coverage threshold)\n")
    else:
        for _, r in cand.iterrows():
            lines.append(
                f"- `{r['run_name']}` | {r['model']} | acc|answered={fmt_pct(r['accuracy_if_answered'])} | coverage={fmt_pct(r['coverage'])} | acc={fmt_pct(r['accuracy_blunt'])}\n"
            )

    lines.append("\n## Cost effectiveness\n")
    df_cost = df_runs.dropna(subset=["cost_est_usd"]).copy()
    if df_cost.empty:
        lines.append("- n/a (no pricing match for these models)\n")
    else:
        best_acc = float(df_cost["accuracy_blunt"].max())
        df_near_best = df_cost[df_cost["accuracy_blunt"] >= (0.9 * best_acc)].copy()
        df_near_best = df_near_best.sort_values(
            ["cost_per_1k_examples_usd", "accuracy_blunt"], ascending=[True, False]
        ).head(10)
        lines.append(f"- Best blunt accuracy among included runs: {fmt_pct(best_acc)}\n")
        lines.append("- Lowest estimated $/1k among runs within 90% of best accuracy:\n")
        for _, r in df_near_best.iterrows():
            lines.append(
                f"  - `{r['run_name']}` | {r['model']} | acc={fmt_pct(r['accuracy_blunt'])} | $/1k={fmt_money(r.get('cost_per_1k_examples_usd'))} | $/correct={fmt_money(r.get('cost_per_correct_usd'))}\n"
            )

        df_best_value = df_cost.copy()
        df_best_value["correct_per_usd"] = df_best_value["correct"] / df_best_value["cost_est_usd"]
        df_best_value = df_best_value.sort_values(
            ["correct_per_usd", "accuracy_blunt"], ascending=[False, False]
        ).head(10)
        lines.append("- Most correct predictions per $ (can favor low-cost, lower-accuracy runs):\n")
        for _, r in df_best_value.iterrows():
            lines.append(
                f"  - `{r['run_name']}` | {r['model']} | correct/$={r['correct_per_usd']:.1f} | acc={fmt_pct(r['accuracy_blunt'])} | unk={fmt_pct(r['unknown_rate'])}\n"
            )

    lines.append("\n## Reasoned (max_tokens=1000) vs short (max_tokens=100)\n")
    df_tok = df_runs.copy()
    df_tok["max_tokens_effective"] = df_tok["run_max_tokens"].fillna(df_tok["max_tokens_tag"])
    if df_tok["max_tokens_effective"].isna().all():
        lines.append("- n/a (missing max_tokens in summaries and run names)\n")
    else:
        roll = (
            df_tok.groupby(["model", "max_tokens_effective"], dropna=False)
            .agg(
                runs=("run_name", "count"),
                acc_mean=("accuracy_blunt", "mean"),
                acc_max=("accuracy_blunt", "max"),
                unk_mean=("unknown_rate", "mean"),
                cost_1k_median=("cost_per_1k_examples_usd", "median"),
            )
            .reset_index()
            .sort_values(["model", "max_tokens_effective"])
        )
        for _, r in roll.iterrows():
            mt = r["max_tokens_effective"]
            mt_s = "n/a" if pd.isna(mt) else str(int(mt))
            lines.append(
                f"- {r['model']} | max_tokens={mt_s} | runs={int(r['runs'])} | acc_max={fmt_pct(r['acc_max'])} | acc_mean={fmt_pct(r['acc_mean'])} | unk_mean={fmt_pct(r['unk_mean'])} | median $/1k={fmt_money(r['cost_1k_median'])}\n"
            )

    lines.append("\n## Model-level rollups\n")
    grp = (
        df_runs.groupby("model")
        .agg(
            runs=("run_name", "count"),
            acc_mean=("accuracy_blunt", "mean"),
            acc_max=("accuracy_blunt", "max"),
            bal_mean=("balanced_accuracy", "mean"),
            bal_max=("balanced_accuracy", "max"),
            f1_mean=("macro_f1", "mean"),
            f1_max=("macro_f1", "max"),
            unk_mean=("unknown_rate", "mean"),
            cond_acc_mean=("accuracy_if_answered", "mean"),
            cost_1k_median=("cost_per_1k_examples_usd", "median"),
        )
        .sort_values(["acc_max", "f1_max"], ascending=[False, False])
        .reset_index()
    )
    for _, r in grp.iterrows():
        lines.append(
            f"- {r['model']} | runs={int(r['runs'])} | acc_max={fmt_pct(r['acc_max'])} | bal_max={fmt_pct(r['bal_max'])} | f1_max={fmt_pct(r['f1_max'])} | acc_mean={fmt_pct(r['acc_mean'])} | bal_mean={fmt_pct(r['bal_mean'])} | f1_mean={fmt_pct(r['f1_mean'])} | unk_mean={fmt_pct(r['unk_mean'])} | median $/1k={fmt_money(r['cost_1k_median'])}\n"
        )

    lines.append("\n## Best config per model\n")
    best = df_runs.sort_values(["accuracy_blunt", "unknown_rate"], ascending=[False, True]).groupby("model").head(1)
    for _, r in best.iterrows():
        lines.append(
            f"- {r['model']} | `{r['run_name']}` | acc={fmt_pct(r['accuracy_blunt'])} | balAcc={fmt_pct(r.get('balanced_accuracy'))} | macroF1={fmt_pct(r.get('macro_f1'))} | unk={fmt_pct(r['unknown_rate'])} | t={r.get('temperature_tag')} | p={r.get('top_p_tag')} | m={r.get('max_tokens_tag')} | $/1k={fmt_money(r.get('cost_per_1k_examples_usd'))}\n"
        )

    def _parse_training_params(v: Any) -> dict[str, Any] | None:
        if isinstance(v, dict):
            return v
        if isinstance(v, str) and v.strip().startswith("{"):
            try:
                j = json.loads(v)
                return j if isinstance(j, dict) else None
            except Exception:
                return None
        return None

    def _infer_inherited_epochs(tp: dict[str, Any]) -> float | None:
        resume_from = tp.get("resume_from") or ""
        if not isinstance(resume_from, str) or not resume_from:
            return None
        s = resume_from.lower()
        if "/weights/" in s:
            s = s.split("/weights/", 1)[1]
        elif "/sampler_weights/" in s:
            s = s.split("/sampler_weights/", 1)[1]
        else:
            s = s.split("/")[-1]
        m = re.search(r"(?<![a-z0-9])e(\d+)(?![a-z0-9])", s)
        if not m:
            m = re.search(r"epoch(\d+)", s)
        if not m:
            return None
        try:
            return float(int(m.group(1)))
        except Exception:
            return None

    def _is_finetuned_row(r: pd.Series) -> bool:
        rn = str(r.get("run_name") or "")
        rr = str(r.get("run_root") or "")
        tt = str(r.get("training_type") or "")
        return (
            ("finetuned" in rr.lower())
            or ("lora" in rn.lower())
            or (tt.lower() == "lora")
        )

    lines.append("\n## Fine-tuned (LoRA) runs\n")
    if df_runs.empty:
        lines.append("- n/a\n")
    else:
        ft_mask = df_runs.apply(_is_finetuned_row, axis=1)
        df_ft = df_runs[ft_mask].copy()
        if df_ft.empty:
            lines.append("- n/a\n")
        else:
            df_ft = df_ft.sort_values(
                ["accuracy_blunt", "macro_f1", "unknown_rate"], ascending=[False, False, True]
            )
            lines.append(
                "| run_name | model | prompt_style | mode | few_shot | inherited_epochs | epochs | total_epochs | lr | batch | balanced | acc | balAcc | macroF1 | unk |\n"
            )
            lines.append(
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
            )
            for _, r in df_ft.iterrows():
                tp = _parse_training_params(r.get("training_params")) or {}
                rank = tp.get("rank")
                epochs_done = tp.get("epochs_completed")
                epochs = tp.get("epochs")
                if epochs_done is None and isinstance(epochs, (int, float)) and not math.isnan(float(epochs)):
                    epochs_done = float(epochs)
                lr = tp.get("learning_rate")
                bs = tp.get("batch_size")
                bal = tp.get("balanced")
                if tp.get("conversion_only") is True or tp.get("did_update_weights") is False:
                    lr = None
                    bs = None
                    bal = None
                if bal is None and tp.get("inherited_hint_balanced") is True:
                    bal = "inherited(true)"
                mode = tp.get("mode") or ("eval_only" if tp.get("eval_only") else "train")
                inherited_epochs = _infer_inherited_epochs(tp)
                total_epochs = None
                if inherited_epochs is None and epochs_done is not None:
                    inherited_epochs = 0.0
                if inherited_epochs is not None and epochs_done is not None:
                    total_epochs = float(inherited_epochs) + float(epochs_done)
                fs = tp.get("few_shot") if isinstance(tp, dict) else None
                fs_enabled = bool(fs.get("enabled")) if isinstance(fs, dict) else False
                fs_label = "yes" if fs_enabled else "no"

                def _fmt_basic(x: Any) -> str:
                    if x is None or (isinstance(x, float) and math.isnan(x)):
                        return "n/a"
                    return str(x)

                def _fmt_lr(x: Any) -> str:
                    try:
                        return f"{float(x):.1e}"
                    except Exception:
                        return "n/a"

                lines.append(
                    f"| `{r['run_name']}` | {r['model']} | {_fmt_basic(r.get('prompt_style'))} | {_fmt_basic(mode)} | {fs_label} | {_fmt_basic(inherited_epochs)} | {_fmt_basic(epochs)} | {_fmt_basic(total_epochs)} | {_fmt_lr(lr)} | {_fmt_basic(bs)} | {_fmt_basic(bal)} | {fmt_pct(r.get('accuracy_blunt'))} | {fmt_pct(r.get('balanced_accuracy'))} | {fmt_pct(r.get('macro_f1'))} | {fmt_pct(r.get('unknown_rate'))} |\n"
                )

            lines.append("\n### LoRA checkpoints\n")
            for _, r in df_ft.iterrows():
                tp = _parse_training_params(r.get("training_params")) or {}
                sampler_path = tp.get("final_sampler_checkpoint_path") or tp.get("saved_state_path")
                train_path = tp.get("final_training_checkpoint_path")
                training_run_id = tp.get("training_run_id")
                init_from = tp.get("resume_from") or tp.get("eval_from")
                bits = []
                if training_run_id:
                    bits.append(f"train_id={training_run_id}")
                if init_from:
                    bits.append(f"init_from={init_from}")
                if sampler_path:
                    bits.append(f"sampler={sampler_path}")
                if train_path:
                    bits.append(f"train_ckpt={train_path}")
                if bits:
                    lines.append(f"- `{r['run_name']}` | " + " | ".join(bits) + "\n")

    # Most difficult examples (by average correctness across runs).
    lines.append("\n## Hardest examples (by correctness rate across all runs)\n")
    df_rec_ans = df_records.copy()
    df_rec_ans["is_correct"] = (df_rec_ans["severity"] == "correct").astype(int)
    difficulty = (
        df_rec_ans.groupby("dataset_index")
        .agg(
            seen=("run_name", "count"),
            correct_rate=("is_correct", "mean"),
            unknown_rate=("severity", lambda s: (s == "unknown").mean()),
        )
        .sort_values(["correct_rate", "seen"], ascending=[True, False])
        .head(20)
        .reset_index()
    )
    for _, r in difficulty.iterrows():
        lines.append(
            f"- dataset_index={int(r['dataset_index'])} | seen={int(r['seen'])} | correct_rate={fmt_pct(r['correct_rate'])} | unknown_rate={fmt_pct(r['unknown_rate'])}\n"
        )

    lines.append("\n## Plots\n")
    for key in [
        "top_runs_accuracy",
        "top_runs_balanced_accuracy",
        "top_runs_macro_f1",
        "top_runs_macro_precision",
        "conditional_accuracy_vs_unknown",
        "metrics_vs_temperature",
        "metrics_vs_top_p",
        "metrics_by_training_type",
        "metrics_by_prompt_style",
        "lora_metrics_by_prompt_style",
        "metrics_by_few_shot",
        "paired_nonlora_vs_lora",
        "paired_zeroshot_vs_fewshot",
        "paired_lora_zeroshot_vs_fewshot",
        "balanced_accuracy_vs_unknown",
        "macro_f1_vs_unknown",
        "macro_precision_vs_unknown",
        "macro_f1_vs_blunt",
        "macro_precision_vs_blunt",
        "balanced_vs_blunt",
        "accuracy_vs_cost",
        "balanced_accuracy_vs_cost",
        "macro_f1_vs_cost",
        "macro_precision_vs_cost",
        "pareto_accuracy_vs_cost",
        "pareto_balanced_accuracy_vs_cost",
        "pareto_macro_f1_vs_cost",
        "pareto_macro_precision_vs_cost",
        "best_runs_error_composition",
        "error_profile",
    ]:
        if key in artifacts:
            rel = artifacts[key].relative_to(out_dir)
            lines.append(f"- `{rel.as_posix()}`\n")

    # Link a few confusion matrices.
    cm_paths = [p for k, p in artifacts.items() if str(k).startswith("confusion_")]
    cm_paths = sorted(cm_paths)[:12]
    if cm_paths:
        lines.append("\n### Confusion matrices (best runs)\n")
        for p in cm_paths:
            lines.append(f"- `{p.relative_to(out_dir).as_posix()}`\n")

    report_path.write_text("".join(lines), encoding="utf-8")
    return report_path


def write_overview_report(
    out_dir: Path,
    *,
    run_roots: list[Path],
    df_runs_all: pd.DataFrame,
    all_report: Path,
    task_reports: dict[int, Path],
) -> Path:
    p = out_dir / "overview.md"
    lines: list[str] = []
    lines.append("# Tinker runs: overview\n")
    lines.append("Generated by `analysis/analyze_tinker_runs.py`.\n")
    lines.append("\n## Combined report\n")
    lines.append(f"- all tasks: `{all_report.relative_to(out_dir).as_posix()}`\n")
    lines.append("\n## Run roots\n")
    for rr in run_roots:
        lines.append(f"- `{rr.name}`\n")

    lines.append("\n## Tasks discovered\n")
    tasks = sorted([int(x) for x in df_runs_all["task_index"].dropna().unique()])
    for t in tasks:
        rel = task_reports[t].relative_to(out_dir)
        lines.append(f"- task {t}: `{rel.as_posix()}`\n")

    p.write_text("".join(lines), encoding="utf-8")
    return p


def write_root_report(out_dir: Path) -> Path:
    p = out_dir / "report.md"
    lines = [
        "# Tinker runs: reports\n",
        "Open `overview.md` for the entry point.\n",
        "\n",
        "- `overview.md`\n",
        "- `all/report.md`\n",
        "- `task_*/report.md`\n",
    ]
    p.write_text("".join(lines), encoding="utf-8")
    return p


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze tinker_runs* folders and generate plots + report.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Project root to scan.")
    parser.add_argument("--out", type=Path, default=Path("analysis_artifacts/latest"), help="Output directory.")
    args = parser.parse_args()

    run_roots = find_tinker_run_roots(args.root)
    if not run_roots:
        raise SystemExit(f"No tinker_runs* directories found under {args.root.resolve()}")

    dfs_runs: list[pd.DataFrame] = []
    dfs_records: list[pd.DataFrame] = []
    for rr in run_roots:
        df_runs, df_records = compute_run_metrics(rr)
        if not df_runs.empty:
            dfs_runs.append(df_runs)
        if not df_records.empty:
            dfs_records.append(df_records)

    df_runs_all = pd.concat(dfs_runs, ignore_index=True) if dfs_runs else pd.DataFrame()
    df_records_all = pd.concat(dfs_records, ignore_index=True) if dfs_records else pd.DataFrame()

    ensure_dir(args.out)

    out_all = args.out / "all"
    ensure_dir(out_all)
    artifacts_all = plot_all(df_runs_all, df_records_all, out_all)
    report_all = write_report(df_runs_all, df_records_all, out_all, artifacts_all)

    task_reports: dict[int, Path] = {}
    tasks = sorted([int(x) for x in df_runs_all["task_index"].dropna().unique()])
    for task in tasks:
        df_runs_t = df_runs_all[df_runs_all["task_index"] == task].copy()
        df_records_t = df_records_all[df_records_all["task_index"] == task].copy()
        out_task = args.out / f"task_{task}"
        ensure_dir(out_task)
        artifacts = plot_all(df_runs_t, df_records_t, out_task)
        task_reports[task] = write_report(
            df_runs_t, df_records_t, out_task, artifacts, task_index=task
        )

    overview = write_overview_report(
        args.out,
        run_roots=run_roots,
        df_runs_all=df_runs_all,
        all_report=report_all,
        task_reports=task_reports,
    )
    write_root_report(args.out)
    print(f"Wrote overview: {overview.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
