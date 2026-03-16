import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import tinker
from datasets import load_dataset
from tinker import types
from transformers import AutoTokenizer

# Map each task index to the teammate and the env var that should hold their Tinker API key.
TASK_KEY_ENV: Dict[int, Tuple[str, str]] = {
    0: ("Bilal", "TINKER_API_KEY_BILAL"),
    1: ("Nihat", "TINKER_API_KEY_NIHAT"),
    2: ("Kemal", "TINKER_API_KEY_KEMAL"),
    3: ("Tuna", "TINKER_API_KEY_TUNA"),
    4: ("Efe", "TINKER_API_KEY_EFE"),
}

ALLOWED_LABELS = {"Clear Reply", "Clear Non-Reply", "Ambivalent", "Unknown"}

# Decoding grids per prompt style to ensure all combinations are covered.

DECODING_GRIDS: Dict[str, dict] = {
    "base": {
        "max_tokens": [100],
        "temperature": [0.0, 0.5, 0.8, 1.2],
        "top_p": [1.0, 0.9, 0.7],
        # Stop at ]] to capture the complete [[FINAL: label]] format
        "stop": ["]]", "\n\n"],
    },
    "reasoned": {
        "max_tokens": [1000],
        "temperature": [0.0, 0.3, 0.6, 1.0],
        "top_p": [1.0, 0.9, 0.7],
        # For reasoned style, allow more text but stop at double newline or ]]
        "stop": ["]]", "\n\n\n"],
    },
}
"""
# Active decoding grid for sanity tests - simpler config for quick validation
DECODING_GRIDS: Dict[str, dict] = {
    "base": {
        "max_tokens": [100],
        "temperature": [1],
        "top_p": [0.9],
        # Stop at ]] to capture [[FINAL: label]] format, or \n\n for fallback
        "stop": ["]]", "\n\n"],
    },
    "reasoned": {
        "max_tokens": [1000],
        "temperature": [1],
        "top_p": [0.9],
        # For reasoned style, stop at ]] or triple newline
        "stop": ["]]", "\n\n\n"],
    },
}
"""
# Model variants per task (name_prefix should include teammate identifier).
MODEL_VARIANTS: Dict[int, List[dict]] = {
    # Task 0: Bilal -> Llama 3.x family (gated; needs HF access).
    0: [
        {
            "name_prefix": "bilal_llama3_1b_base",
            "model_env": "MODEL_BILAL_LLAMA3_1B_BASE",
            "model": "meta-llama/Llama-3.2-1B",
            "training_type": "Base",
            "styles": ["base"],
            "notes": "Compact base",
        },
        {
            "name_prefix": "bilal_llama3_3b_base",
            "model_env": "MODEL_BILAL_LLAMA3_3B_BASE",
            "model": "meta-llama/Llama-3.2-3B",
            "training_type": "Base",
            "styles": ["base"],
            "notes": "Small base",
        },
        {
            "name_prefix": "bilal_llama3_8b_instruct",
            "model_env": "MODEL_BILAL_LLAMA3_8B_INSTRUCT",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "training_type": "Instruction",
            "styles": ["base", "reasoned"],
            "notes": "Llama3 instruct small",
        },
        {
            "name_prefix": "bilal_llama3_70b_instruct",
            "model_env": "MODEL_BILAL_LLAMA3_70B_INSTRUCT",
            "model": "meta-llama/Llama-3.3-70B-Instruct",
            "training_type": "Instruction",
            "styles": ["base", "reasoned"],
            "notes": "Llama3 instruct large",
        },
    ],
    # Task 1: Nihat -> GPT-OSS family (20B/120B).
    1: [
        {
            "name_prefix": "nihat_gptoss_20b",
            "model_env": "MODEL_NIHAT_GPTOSS_20B",
            "model": "openai/gpt-oss-20b",
            "training_type": "Reasoning",
            "styles": ["base", "reasoned"],
            "notes": "Smaller GPT-OSS",
        },
        {
            "name_prefix": "nihat_gptoss_120b",
            "model_env": "MODEL_NIHAT_GPTOSS_120B",
            "model": "openai/gpt-oss-120b",
            "training_type": "Reasoning",
            "styles": ["base", "reasoned"],
            "notes": "Larger GPT-OSS",
        },
    ],
    # Task 2: Kemal -> Qwen3 family (compact, small, medium, large).
    2: [
        {
            "name_prefix": "kemal_qwen3_4b_instruct",
            "model_env": "MODEL_KEMAL_QWEN3_4B_INSTRUCT",
            "model": "Qwen/Qwen3-4B-Instruct-2507",
            "training_type": "Instruction",
            "styles": ["base"],
            "notes": "Compact instruct (dense)",
        },
        {
            "name_prefix": "kemal_qwen3_8b_base",
            "model_env": "MODEL_KEMAL_QWEN3_8B_BASE",
            "model": "Qwen/Qwen3-8B-Base",
            "training_type": "Base",
            "styles": ["base"],
            "notes": "Small base (dense)",
        },
        {
            "name_prefix": "kemal_qwen3_30b_instruct",
            "model_env": "MODEL_KEMAL_QWEN3_30B_INSTRUCT",
            "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "training_type": "Instruction",
            "styles": ["base"],
            "notes": "Medium instruct (MoE)",
        },
        {
            "name_prefix": "kemal_qwen3_30b_base",
            "model_env": "MODEL_KEMAL_QWEN3_30B_BASE",
            "model": "Qwen/Qwen3-30B-A3B-Base",
            "training_type": "Base",
            "styles": ["reasoned"],
            "notes": "Medium base (MoE) with thinking prompt",
        },
        {
            "name_prefix": "kemal_qwen3_235b_instruct",
            "model_env": "MODEL_KEMAL_QWEN3_235B_INSTRUCT",
            "model": "Qwen/Qwen3-235B-A22B-Instruct-2507",
            "training_type": "Instruction",
            "styles": ["base"],
            "notes": "Large instruct (MoE)",
        },
    ],
    # Task 3: Tuna -> DeepSeek family (base vs hybrid), plus dense Qwen3-32B for contrast.
    3: [
        {
            "name_prefix": "tuna_deepseek_v31_hybrid",
            "model_env": "MODEL_TUNA_DEEPSEEK_V31",
            "model": "deepseek-ai/DeepSeek-V3.1",
            "training_type": "Hybrid",
            "styles": ["base"],
            "notes": "DeepSeek V3.1 hybrid MoE",
        },
        {
            "name_prefix": "tuna_deepseek_v31_base",
            "model_env": "MODEL_TUNA_DEEPSEEK_V31_BASE",
            "model": "deepseek-ai/DeepSeek-V3.1-Base",
            "training_type": "Base",
            "styles": ["reasoned"],
            "notes": "DeepSeek base with thinking prompt",
        },
        {
            "name_prefix": "tuna_qwen3_32b_hybrid",
            "model_env": "MODEL_TUNA_QWEN3_32B",
            "model": "Qwen/Qwen3-32B",
            "training_type": "Hybrid",
            "styles": ["base"],
            "notes": "Dense medium hybrid contrast",
        },
    ],
    # Task 4: Efe -> Vision and reasoning variants (Qwen-VL vs Kimi thinking).
    4: [
        {
            "name_prefix": "efe_qwen3_vl_30b_instruct",
            "model_env": "MODEL_EFE_QWEN3_VL_30B",
            "model": "Qwen/Qwen3-VL-30B-A3B-Instruct",
            "training_type": "Vision",
            "styles": ["base"],
            "notes": "Vision-capable medium MoE",
        },
        {
            "name_prefix": "efe_qwen3_vl_235b_instruct",
            "model_env": "MODEL_EFE_QWEN3_VL_235B",
            "model": "Qwen/Qwen3-VL-235B-A22B-Instruct",
            "training_type": "Vision",
            "styles": ["base"],
            "notes": "Vision large MoE",
        },
        {
            "name_prefix": "efe_kimi_k2_thinking",
            "model_env": "MODEL_EFE_KIMI_K2_THINKING",
            "model": "moonshotai/Kimi-K2-Thinking",
            "training_type": "Reasoning",
            "styles": ["reasoned"],
            "notes": "Kimi reasoning",
        },
    ],
}


def build_decoding_profiles() -> Dict[str, List[dict]]:
    profiles: Dict[str, List[dict]] = {}
    for style, grid in DECODING_GRIDS.items():
        style_profiles = []
        for temp in grid["temperature"]:
            for top_p in grid["top_p"]:
                for max_tok in grid["max_tokens"]:
                    name = f"{style}_t{temp}_p{top_p}_m{max_tok}".replace(".", "")
                    style_profiles.append(
                        {
                            "name": name,
                            "prompt_style": style,
                            "max_tokens": max_tok,
                            "temperature": temp,
                            "top_p": top_p,
                            "stop": grid.get("stop"),
                        }
                    )
        profiles[style] = style_profiles
    return profiles


def build_team_runs() -> Dict[int, List[dict]]:
    decoding_profiles = build_decoding_profiles()
    runs: Dict[int, List[dict]] = {}
    for task_idx, variants in MODEL_VARIANTS.items():
        task_runs = []
        for variant in variants:
            for style in variant["styles"]:
                for profile in decoding_profiles[style]:
                    task_runs.append(
                        {
                            "name": f"{variant['name_prefix']}_{profile['name']}",
                            "model_env": variant.get("model_env"),
                            "model": variant["model"],
                            "training_type": variant["training_type"],
                            "prompt_style": profile["prompt_style"],
                            "max_tokens": profile["max_tokens"],
                        "temperature": profile["temperature"],
                        "top_p": profile.get("top_p", 1.0),
                        "stop": profile.get("stop"),
                        "notes": variant.get("notes"),
                    }
                )
        runs[task_idx] = task_runs
    return runs


TEAM_RUNS: Dict[int, List[dict]] = build_team_runs()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run QEvasion clarity classification tests through Tinker. "
            "Tasks split the *testing configurations*, not the dataset."
        )
    )
    parser.add_argument(
        "--task",
        type=int,
        required=False,
        choices=range(5),
        help=(
            "Task ID (0-4). Selects which teammate's API key and which run "
            "configs to execute."
        ),
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "test"],
        help="Which dataset split to score.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of examples to process (per run).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tinker_runs"),
        help="Where to store jsonl outputs and summary.",
    )
    parser.add_argument(
        "--summary-name",
        default=None,
        help=(
            "Optional summary filename within --output-dir "
            "(default: task_<task>_summary.json). Useful to avoid collisions across terminals."
        ),
    )
    parser.add_argument(
        "--run-ids",
        default=None,
        help=(
            "Comma-separated run config names to execute. "
            "If omitted, this task executes the configs assigned to that teammate in TEAM_RUNS."
        ),
    )
    parser.add_argument(
        "--sanity",
        action="store_true",
        help="Run a 1-sample smoke test for ALL tasks to verify keys/model access.",
    )
    parser.add_argument(
        "--few-shot",
        action="store_true",
        help="Prepend a fixed few-shot block (selected from the training split by default) to every eval prompt.",
    )
    parser.add_argument(
        "--few-shot-split",
        default="train",
        choices=["train", "test"],
        help="Dataset split used to pick few-shot examples (default: train).",
    )
    parser.add_argument(
        "--few-shot-per-class",
        type=int,
        default=1,
        help="Number of few-shot examples per gold label (default: 1 => total 3 examples).",
    )
    parser.add_argument("--few-shot-seed", type=int, default=42, help="Seed used when few-shot strategy is random.")
    parser.add_argument(
        "--few-shot-strategy",
        default="shortest_chars",
        choices=["shortest_chars", "random"],
        help="How to pick few-shot examples per class (default: shortest by character length).",
    )
    return parser.parse_args()


def _few_shot_completion_text(*, label: str, style: str) -> str:
    if style == "reasoned":
        return f"[[FINAL: {label}]]"
    return f" {label}]]"


def _select_few_shot_examples(
    *,
    split: str,
    per_class: int,
    seed: int,
    strategy: str,
) -> list[dict]:
    ds = load_dataset("ailsntua/QEvasion")[split]
    rng = __import__("random").Random(int(seed))

    by_label: Dict[str, List[int]] = {lbl: [] for lbl in ["Clear Reply", "Clear Non-Reply", "Ambivalent"]}
    for i in range(len(ds)):
        ex = ds[int(i)]
        gold = ex.get("clarity_label") or ex.get("label")
        if gold in by_label:
            by_label[gold].append(int(i))

    out: list[dict] = []
    for lbl, idxs in by_label.items():
        if not idxs:
            continue
        if strategy == "random":
            rng.shuffle(idxs)
            pick = idxs[: int(per_class)]
        else:
            scored = []
            for idx in idxs:
                ex = ds[int(idx)]
                q = str(ex.get("question") or "")
                a = str(ex.get("interview_answer") or "")
                scored.append((len(q) + len(a), int(idx)))
            scored.sort(key=lambda x: (x[0], x[1]))
            pick = [idx for _, idx in scored[: int(per_class)]]
        for idx in pick:
            ex = ds[int(idx)]
            out.append(
                {
                    "dataset_index": int(idx),
                    "gold_label": lbl,
                    "question": str(ex.get("question") or ""),
                    "answer": str(ex.get("interview_answer") or ""),
                }
            )

    out.sort(key=lambda d: (["Clear Reply", "Clear Non-Reply", "Ambivalent"].index(d["gold_label"]), d["dataset_index"]))
    return out


def configure_api(task_idx: int) -> str:
    teammate, env_var = TASK_KEY_ENV[task_idx]
    api_key = os.getenv(env_var)
    if not api_key and env_var.startswith("tml-"):
        # Allow embedding the literal key instead of an env var name.
        api_key = env_var
    if not api_key:
        raise SystemExit(
            f"Missing API key for task {task_idx} ({teammate}). "
            f"Set the {env_var} environment variable."
        )
    os.environ["TINKER_API_KEY"] = api_key
    return teammate


def get_hf_token() -> str | None:
    return os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")


def all_runs_by_name() -> Dict[str, dict]:
    runs = {}
    for cfg_list in TEAM_RUNS.values():
        for cfg in cfg_list:
            runs[cfg["name"]] = cfg
    return runs


def resolve_runs(task_idx: int, run_ids: str | None) -> List[dict]:
    if run_ids:
        requested = [rid.strip() for rid in run_ids.split(",") if rid.strip()]
        name_to_cfg = all_runs_by_name()
        missing = [rid for rid in requested if rid not in name_to_cfg]
        if missing:
            raise SystemExit(f"Unknown run ids: {missing}. Known: {list(name_to_cfg)}")
        return [name_to_cfg[rid] for rid in requested]

    if task_idx not in TEAM_RUNS:
        raise SystemExit(f"No run configurations for task {task_idx}.")
    return TEAM_RUNS[task_idx]


def normalize_label(text: str) -> str:
    """
    Extract the clarity label from model output.

    Priority order:
    1. [[FINAL: <label>]] delimiter (our explicit format)
    2. GPT-OSS style <|channel|>final<|message|><label><|return|>
    3. First valid label on its own line
    4. Last valid label found anywhere (for CoT outputs)
    5. Heuristic keyword matching
    """

    raw = text.strip()
    if not raw:
        return "Unknown"

    # Canonical label mapping helper
    def canonicalize(s: str) -> str | None:
        """Map variations to canonical labels."""
        s = s.strip().lower()
        # Remove common punctuation and formatting
        s = s.strip(" *()[]{}\"'.,!?:-")
        s = s.replace("-", " ").replace("_", " ")

        if not s or s in {"??", "???", "...", "none", "unknown", "n/a"}:
            return None
        if all(ch in "?.!\"'*" for ch in s) or s.isdigit():
            return None

        # Clear Non-Reply patterns (check first - more specific)
        if any(pattern in s for pattern in ["clear non reply", "clear non-reply", "clearnonreply", "non reply", "non-reply", "nonreply"]):
            return "Clear Non-Reply"

        # Ambivalent patterns
        if any(pattern in s for pattern in ["ambivalent", "ambiguous"]):
            return "Ambivalent"
        if s.startswith("amb") and "non" not in s:
            return "Ambivalent"

        # Clear Reply patterns (check last - less specific)
        if any(pattern in s for pattern in ["clear reply", "clearreply"]):
            return "Clear Reply"
        if s in {"reply", "answer", "clear"}:
            return "Clear Reply"

        return None

    # Remove common stop/artifact tokens from raw text for processing
    working = raw
    for token in [
        "<|end_of_text|>", "<|eot_id|>", "<|end|>", "<|endoftext|>",
        "<｜end▁of▁sentence｜>", "<｜end_of_sentence｜>", "</s>", "<|im_end|>",
    ]:
        working = working.replace(token, "")

    lowered = working.lower()

    # ============================================================
    # PRIORITY 1: Extract from [[FINAL: <label>]] delimiter
    # ============================================================
    # Match [[FINAL: <label>]] or [[FINAL:<label>]] with optional whitespace
    final_match = re.search(r'\[\[FINAL:\s*([^\]]+)\]\]', working, re.IGNORECASE)
    if final_match:
        candidate = canonicalize(final_match.group(1))
        if candidate:
            return candidate

    # Also check for partial [[FINAL: <label> without closing ]]
    # (model might have been cut off or continued after)
    final_partial = re.search(r'\[\[FINAL:\s*([^\]\[\n]+)', working, re.IGNORECASE)
    if final_partial:
        candidate = canonicalize(final_partial.group(1).split('\n')[0])
        if candidate:
            return candidate

    # ============================================================
    # PRIORITY 2: GPT-OSS structured format
    # <|channel|>final<|message|>LABEL<|return|>
    # ============================================================
    if "<|channel|>final" in lowered and "<|message|>" in lowered:
        segment = lowered.split("<|channel|>final", 1)[1]
        if "<|message|>" in segment:
            segment = segment.split("<|message|>", 1)[1]
        # Trim at the next special marker if present
        for marker in ["<|return|>", "<|start|>", "<|assistant|>", "<|end|>", "<|channel|>"]:
            if marker in segment:
                segment = segment.split(marker, 1)[0]
        candidate = canonicalize(segment)
        if candidate:
            return candidate

    # Strip remaining structured markers for further processing
    for marker in ["<|start|>", "<|assistant|>", "<|message|>", "<|return|>", "<|channel|>"]:
        lowered = lowered.replace(marker, " ")

    # ============================================================
    # PRIORITY 3: First clean label on its own line
    # ============================================================
    lines = lowered.strip().splitlines()
    for line in lines:
        line = line.strip()
        # Skip empty lines or lines that look like explanations
        if not line or len(line) > 50:
            continue
        candidate = canonicalize(line)
        if candidate:
            return candidate

    # ============================================================
    # PRIORITY 4: Last valid label in CoT-style output
    # (Reasoning models might explain then give answer at end)
    # ============================================================
    last_found = None
    for line in lines:
        candidate = canonicalize(line)
        if candidate:
            last_found = candidate
        # Also check for inline patterns like "the answer is Clear Reply" or "This is a clear non-reply"
        for pattern, label in [
            (r"(?:answer|classification|label|thus|therefore|so|this is)\s*(?:is|a|:)?\s*(clear non[- ]?reply)", "Clear Non-Reply"),
            (r"(?:answer|classification|label|thus|therefore|so|this is)\s*(?:is|a|:)?\s*(ambivalent)", "Ambivalent"),
            (r"(?:answer|classification|label|thus|therefore|so|this is)\s*(?:is|a|:)?\s*(clear reply)", "Clear Reply"),
        ]:
            if re.search(pattern, line, re.IGNORECASE):
                last_found = label

    if last_found:
        return last_found

    # ============================================================
    # PRIORITY 5: Scan full text for label keywords
    # ============================================================
    # Check for label keywords anywhere in text (last resort)
    full_text = lowered.replace('\n', ' ')

    # More specific patterns first
    if re.search(r'clear\s+non[- ]?reply', full_text):
        return "Clear Non-Reply"
    if re.search(r'non[- ]?reply', full_text) and 'clear' in full_text:
        return "Clear Non-Reply"
    if 'ambivalent' in full_text or 'ambiguous' in full_text:
        return "Ambivalent"
    if re.search(r'clear\s+reply', full_text):
        return "Clear Reply"

    # ============================================================
    # FALLBACK: Unknown
    # ============================================================
    return "Unknown"


def build_prompt(question: str, answer: str, style: str) -> str:
    # Final answer marker that all models should respect and is easy to parse.
    # Using [[FINAL: ...]] as a clear, unambiguous delimiter.
    if style == "reasoned":
        return (
            "Classify the clarity of the president's answer as one of:\n"
            "- Clear Reply\n"
            "- Clear Non-Reply\n"
            "- Ambivalent\n\n"
            "You may think step-by-step, but you MUST end your response with your final answer "
            "in this exact format: [[FINAL: <label>]]\n\n"
            f"Question: {question}\n\n"
            f"Answer: {answer}\n\n"
            "Provide your reasoning (if any), then your final answer:"
        )
    # Default/base prompt - more direct, no reasoning expected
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


def iter_examples(dataset, limit: int | None) -> Iterable[Tuple[int, dict]]:
    indices = range(len(dataset))
    if limit is not None:
        indices = list(indices)[:limit]
    for i in indices:
        yield i, dataset[int(i)]


def main() -> None:
    args = parse_args()
    if not args.sanity and args.task is None:
        raise SystemExit("Provide --task or enable --sanity to run all tasks.")

    tasks_to_run = list(TEAM_RUNS.keys()) if args.sanity else [args.task]
    dataset = load_dataset("ailsntua/QEvasion")[args.split]
    effective_limit = args.limit if args.limit is not None else (1 if args.sanity else None)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for task_idx in tasks_to_run:
        try:
            teammate = configure_api(task_idx)
        except SystemExit as exc:
            if args.sanity:
                print(f"[sanity] Skipping task {task_idx}: {exc}")
                continue
            raise

        run_cfgs = resolve_runs(task_idx, args.run_ids)
        if not run_cfgs:
            print(f"[task {task_idx}] No configs; skipping.")
            continue

        summaries = []
        for cfg in run_cfgs:
            cfg = dict(cfg)  # shallow copy so env overrides do not mutate defaults
            if "model_env" in cfg:
                cfg["model"] = os.getenv(cfg["model_env"], cfg["model"])

            hf_token = get_hf_token()
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    cfg["model"], trust_remote_code=True, token=hf_token
                )
            except (OSError, ImportError) as exc:
                msg = (
                    f"[task {task_idx} | {cfg['name']}] "
                    f"Skipping model {cfg['model']} (auth/dependency missing?): {exc}"
                )
                print(msg)
                continue
            service_client = tinker.ServiceClient()
            sampling_client = service_client.create_sampling_client(base_model=cfg["model"])

            run_name = cfg["name"]
            few_shot_examples: list[dict] = []
            few_shot_prefix = ""
            if args.few_shot:
                few_shot_examples = _select_few_shot_examples(
                    split=str(args.few_shot_split),
                    per_class=int(args.few_shot_per_class),
                    seed=int(args.few_shot_seed),
                    strategy=str(args.few_shot_strategy),
                )
                if {x["gold_label"] for x in few_shot_examples} != {"Clear Reply", "Clear Non-Reply", "Ambivalent"}:
                    raise SystemExit(
                        f"Few-shot requested but could not find 1 example per label in split='{args.few_shot_split}'."
                    )
                # Tag run_name and build prefix using this run's prompt style.
                run_name = f"{run_name}_fs{int(args.few_shot_per_class)}pc"
                chunks = []
                for ex in few_shot_examples:
                    chunks.append(
                        build_prompt(ex["question"], ex["answer"], cfg["prompt_style"])
                        + _few_shot_completion_text(label=str(ex["gold_label"]), style=cfg["prompt_style"])
                    )
                few_shot_prefix = "\n\n".join(chunks).rstrip() + "\n\n"

            records_path = args.output_dir / f"{run_name}.task{task_idx}.jsonl"
            processed = 0
            correct = 0
            start_time = time.time()

            with records_path.open("w", encoding="utf-8") as fout:
                for row_idx, sample in iter_examples(dataset, effective_limit):
                    question = sample.get("question", "")
                    answer = sample.get("interview_answer", "")
                    gold = sample.get("clarity_label") or sample.get("label")

                    prompt_text = f"{few_shot_prefix}{build_prompt(question, answer, cfg['prompt_style'])}"
                    prompt = types.ModelInput.from_ints(
                        tokenizer.encode(prompt_text, add_special_tokens=True)
                    )
                    params = types.SamplingParams(
                        max_tokens=cfg["max_tokens"],
                        temperature=cfg["temperature"],
                        top_p=cfg.get("top_p", 1.0),
                        stop=cfg.get("stop"),
                    )

                    try:
                        result = sampling_client.sample(
                            prompt=prompt,
                            sampling_params=params,
                            num_samples=1,
                        ).result()
                        decoded = tokenizer.decode(result.sequences[0].tokens).strip()
                    except Exception as exc:  # pragma: no cover - defensive guard
                        decoded = f"ERROR: {exc}"

                    predicted_label = normalize_label(decoded)
                    processed += 1
                    if gold and predicted_label == gold:
                        correct += 1

                    if predicted_label not in ALLOWED_LABELS:
                        print(
                            f"[task {task_idx} | {cfg['name']}] "
                            f"Unexpected label '{predicted_label}' at dataset_index={row_idx}; "
                            "check raw_model_text."
                        )

                    record = {
                        "dataset_index": row_idx,
                        "question": question,
                        "answer": answer,
                        "prompt": prompt_text,
                        "raw_model_text": decoded,
                        "predicted_label": predicted_label,
                        "gold_label": gold,
                        "run_name": run_name,
                        "model": cfg["model"],
                        "teammate": teammate,
                        "training_type": cfg.get("training_type"),
                        "notes": cfg.get("notes"),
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
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")

                    if processed % 25 == 0:
                        elapsed = time.time() - start_time
                        print(
                            f"[task {task_idx} | {cfg['name']}] processed={processed} "
                            f"acc={(correct / processed) if processed else 0:.3f} "
                            f"elapsed={elapsed:.1f}s"
                        )

            accuracy = (correct / processed) if processed else 0.0
            runtime = time.time() - start_time
            summaries.append(
                {
                    "task_index": task_idx,
                    "teammate": teammate,
                    "run_name": run_name,
                    "model": cfg["model"],
                    "notes": cfg.get("notes"),
                    "training_type": cfg.get("training_type"),
                    "prompt_style": cfg["prompt_style"],
                    "split": args.split,
                    "limit": effective_limit,
                    "processed": processed,
                    "correct": correct,
                    "accuracy": accuracy,
                    "records_path": str(records_path),
                    "runtime_sec": runtime,
                    "sampling_params": {
                        "max_tokens": cfg["max_tokens"],
                        "temperature": cfg["temperature"],
                        "top_p": cfg.get("top_p", 1.0),
                        "stop": cfg.get("stop"),
                    },
                    "few_shot": {
                        "enabled": bool(args.few_shot),
                        "split": str(args.few_shot_split),
                        "per_class": int(args.few_shot_per_class),
                        "strategy": str(args.few_shot_strategy),
                        "seed": int(args.few_shot_seed),
                        "examples": few_shot_examples,
                    },
                }
            )

            print(
                f"[task {task_idx} | {cfg['name']}] "
                f"Saved {processed} rows to {records_path} "
                f"(acc={accuracy:.3f}, runtime={runtime:.1f}s)."
            )

        summary_path = args.output_dir / (str(args.summary_name) if args.summary_name else f"task_{task_idx}_summary.json")
        # Merge into existing summary (replace entries by run_name) so repeated subsets don't clobber each other.
        existing: list[dict] = []
        if summary_path.exists():
            try:
                loaded = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = [x for x in loaded if isinstance(x, dict)]
            except Exception:
                existing = []
        existing_by_name = {x.get("run_name"): x for x in existing if x.get("run_name")}
        for s in summaries:
            existing_by_name[s.get("run_name")] = s
        merged = list(existing_by_name.values())
        summary_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(f"Summary for task {task_idx} written to {summary_path}.")


if __name__ == "__main__":
    main()
