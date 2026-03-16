import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

import tinker
from datasets import load_dataset
from tinker import types
from transformers import AutoTokenizer

import task_runner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe raw output format for models to improve label parsing. "
            "Runs a single sample per model and saves the full generation."
        )
    )
    parser.add_argument(
        "--task",
        type=int,
        choices=range(5),
        default=None,
        help="If set, use the API key from TASK_KEY_ENV for that task and only models in that task.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model ids to probe (overrides task-based selection).",
    )
    parser.add_argument(
        "--dataset-index",
        type=int,
        default=0,
        help="Dataset index to use from the QEvasion test split.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max tokens to generate for the probe (set high to see full format).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.5,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p sampling.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("format_probes"),
        help="Where to store probe outputs (one JSON per model).",
    )
    return parser.parse_args()


def set_api_key(task_idx: int | None) -> None:
    if task_idx is None:
        return
    teammate, env_var = task_runner.TASK_KEY_ENV[task_idx]
    api_key = os.getenv(env_var)
    if not api_key and env_var.startswith("tml-"):
        api_key = env_var
    if not api_key:
        raise SystemExit(
            f"Missing API key for task {task_idx} ({teammate}). "
            f"Set {env_var} in the environment."
        )
    os.environ["TINKER_API_KEY"] = api_key


def models_for_task(task_idx: int | None) -> List[Tuple[str, str]]:
    if task_idx is None:
        return []
    runs = task_runner.build_team_runs().get(task_idx, [])
    seen = set()
    models = []
    for cfg in runs:
        model_id = cfg["model"]
        if model_id in seen:
            continue
        seen.add(model_id)
        models.append((cfg["name"], model_id))
    return models


def resolve_models(args: argparse.Namespace) -> List[Tuple[str, str]]:
    if args.models:
        return [("custom", m.strip()) for m in args.models.split(",") if m.strip()]
    if args.task is not None:
        return models_for_task(args.task)
    raise SystemExit("Specify --models or --task to select which models to probe.")


def main() -> None:
    args = parse_args()
    set_api_key(args.task)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("ailsntua/QEvasion")["test"]
    if args.dataset_index >= len(dataset):
        raise SystemExit(f"dataset_index {args.dataset_index} out of range (max {len(dataset)-1})")
    sample = dataset[args.dataset_index]
    question = sample["question"]
    answer = sample["interview_answer"]

    selections = resolve_models(args)
    print(f"Probing {len(selections)} model(s); output to {args.output_dir}")

    for name_prefix, model_id in selections:
        print(f"\n[probe] {model_id}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        except Exception as exc:
            print(f"  tokenizer load failed: {exc}")
            continue

        prompt_text = (
            "Classify the clarity of the president's answer. "
            "Return exactly one of: Clear Reply, Clear Non-Reply, Ambivalent. "
            "Return only the label; no explanation.\n\n"
            f"Question: {question}\n\n"
            f"Answer: {answer}\n\n"
            "Label:"
        )

        model_input = types.ModelInput.from_ints(
            tokenizer.encode(prompt_text, add_special_tokens=True)
        )
        params = types.SamplingParams(
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            stop=None,
        )

        service_client = tinker.ServiceClient()
        sampling_client = service_client.create_sampling_client(base_model=model_id)

        try:
            result = sampling_client.sample(
                prompt=model_input,
                sampling_params=params,
                num_samples=1,
            ).result()
            output_tokens = result.sequences[0].tokens
            output_text = tokenizer.decode(output_tokens)
        except Exception as exc:
            print(f"  sampling failed: {exc}")
            output_tokens = []
            output_text = f"ERROR: {exc}"

        out = {
            "model": model_id,
            "name_prefix": name_prefix,
            "prompt": prompt_text,
            "token_count": len(output_tokens),
            "output_text": output_text,
            "tokens": output_tokens,
        }
        out_path = args.output_dir / f"{name_prefix.replace('/', '_')}_{model_id.replace('/', '_')}.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        preview = output_text[:400].replace("\n", "\\n")
        print(f"  saved -> {out_path} (tokens={len(output_tokens)}), preview: {preview}")


if __name__ == "__main__":
    main()
