from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import tinker


RUN_NAME_RE = re.compile(r"^(?P<prefix>.+)_t(?P<t>\d\d)_p(?P<p>\d\d)_m(?P<m>\d+)$", re.IGNORECASE)
RANK_IN_PREFIX_RE = re.compile(r"_r(?P<rank>\d+)_", re.IGNORECASE)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _extract_rank_from_run_name(run_name: str) -> int | None:
    m = RANK_IN_PREFIX_RE.search(run_name)
    if not m:
        return None
    try:
        return int(m.group("rank"))
    except Exception:
        return None


def _propose_new_run_name(run_name: str, *, actual_rank: int, suffix: str | None) -> str | None:
    m = RUN_NAME_RE.match(run_name)
    if not m:
        return None
    prefix = m.group("prefix")
    # Replace the first rank marker in the prefix.
    prefix2, n = RANK_IN_PREFIX_RE.subn(f"_r{actual_rank}_", prefix, count=1)
    if n == 0:
        prefix2 = f"{prefix}_r{actual_rank}"
    if suffix and suffix not in prefix2:
        prefix2 = f"{prefix2}_{suffix}"
    return f"{prefix2}_t{m.group('t')}_p{m.group('p')}_m{m.group('m')}"


def _replace_rank_in_text(text: str, *, old_rank: int, new_rank: int) -> str:
    # Conservative: only replace explicit "rank=<n>" or "(rank=<n>)" substrings.
    text = text.replace(f"rank={old_rank}", f"rank={new_rank}")
    text = text.replace(f"(rank={old_rank})", f"(rank={new_rank})")
    return text


def _stream_rewrite_jsonl_run_name(src: Path, dst: Path, *, old: str, new: str) -> None:
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict) and obj.get("run_name") == old:
                obj["run_name"] = new
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _safe_replace_file(src: Path, dst: Path, *, overwrite: bool) -> None:
    if dst.exists():
        if overwrite:
            dst.unlink()
        else:
            raise FileExistsError(str(dst))
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.replace(dst)


def _ensure_unique_run_name(
    run_root: Path, *, desired: str, task_index: int, overwrite: bool
) -> str:
    def exists_for(name: str) -> bool:
        p_jsonl = run_root / f"{name}.task{task_index}.jsonl"
        p_summary = run_root / f"{name}.summary.json"
        p_trainlog = run_root / f"{name}.trainlog.json"
        return any(p.exists() for p in (p_jsonl, p_summary, p_trainlog))

    if overwrite or not exists_for(desired):
        return desired

    m = RUN_NAME_RE.match(desired)
    if not m:
        return desired
    prefix = m.group("prefix")
    tail = f"_t{m.group('t')}_p{m.group('p')}_m{m.group('m')}"
    for i in range(2, 50):
        cand = f"{prefix}_v{i}{tail}"
        if not exists_for(cand):
            return cand
    raise RuntimeError(f"Could not find a unique run name for {desired}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Fix mislabeled finetune runs (e.g., wrong LoRA rank in run_name).")
    ap.add_argument("--root", type=Path, default=Path("tinker_runs_finetuned"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting destination files if they exist.")
    ap.add_argument(
        "--only-model",
        default=None,
        help="Optional model filter (e.g. 'openai/gpt-oss-20b').",
    )
    ap.add_argument(
        "--suffix-from-checkpoint-tag",
        action="store_true",
        default=True,
        help="Append training_params.checkpoint_tag to the run_name prefix (before _tXX_pYY_mZZ) to avoid collisions.",
    )
    args = ap.parse_args()

    run_root = args.root
    if not run_root.exists():
        raise SystemExit(f"Missing run root: {run_root}")

    if not os.getenv("TINKER_API_KEY"):
        raise SystemExit("Set TINKER_API_KEY before running this script (used to read checkpoint metadata).")

    sc = tinker.ServiceClient()
    rest = sc.create_rest_client()

    summaries = sorted(run_root.glob("*.summary.json"))
    if not summaries:
        print(f"No *.summary.json files found under {run_root}")
        return 0

    renames: dict[str, str] = {}
    summary_payloads: dict[str, list[dict[str, Any]]] = {}
    task_index_by_run: dict[str, int] = {}
    for summary_path in summaries:
        data = _load_json(summary_path)
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            continue
        row = data[0]
        run_name = str(row.get("run_name") or "")
        if not run_name:
            continue
        model = str(row.get("model") or "")
        if args.only_model and model != args.only_model:
            continue

        task_index = int(row.get("task_index") or 0)
        task_index_by_run[run_name] = task_index

        tp = row.get("training_params") or {}
        if not isinstance(tp, dict):
            tp = {}
        checkpoint_tag = str(tp.get("checkpoint_tag") or "").strip()
        checkpoint_path = (
            tp.get("final_sampler_checkpoint_path")
            or tp.get("final_training_checkpoint_path")
            or tp.get("saved_state_path")
        )
        if not checkpoint_path:
            continue

        wi = rest.get_weights_info_by_tinker_path(str(checkpoint_path)).result()
        if not wi.is_lora or wi.lora_rank is None:
            continue
        actual_rank = int(wi.lora_rank)

        current_rank = _extract_rank_from_run_name(run_name)
        if current_rank is None or current_rank == actual_rank:
            continue

        suffix = checkpoint_tag if args.suffix_from_checkpoint_tag and checkpoint_tag else None
        proposed = _propose_new_run_name(run_name, actual_rank=actual_rank, suffix=suffix)
        if not proposed:
            continue
        proposed = _ensure_unique_run_name(run_root, desired=proposed, task_index=task_index, overwrite=args.overwrite)

        renames[run_name] = proposed
        summary_payloads[run_name] = data

    if not renames:
        print("No mismatched run_name ranks detected; nothing to do.")
        return 0

    print("Planned renames:")
    for old, new in sorted(renames.items()):
        print(f"- {old} -> {new}")

    if args.dry_run:
        return 0

    # Apply per-run file renames + content rewrites.
    for old, new in renames.items():
        task_index = task_index_by_run.get(old, 0)

        src_jsonl = run_root / f"{old}.task{task_index}.jsonl"
        src_trainlog = run_root / f"{old}.trainlog.json"
        src_summary = run_root / f"{old}.summary.json"

        dst_jsonl = run_root / f"{new}.task{task_index}.jsonl"
        dst_trainlog = run_root / f"{new}.trainlog.json"
        dst_summary = run_root / f"{new}.summary.json"

        # Rewrite JSONL in a temp file, then atomically replace.
        if src_jsonl.exists():
            tmp_fd, tmp_path = tempfile.mkstemp(prefix="rewrite_", suffix=".jsonl", dir=str(run_root))
            os.close(tmp_fd)
            tmp = Path(tmp_path)
            try:
                _stream_rewrite_jsonl_run_name(src_jsonl, tmp, old=old, new=new)
                _safe_replace_file(tmp, dst_jsonl, overwrite=args.overwrite)
                if src_jsonl.exists():
                    src_jsonl.unlink()
            finally:
                tmp.unlink(missing_ok=True)

        # Summary payload rewrite.
        payload = summary_payloads.get(old)
        if payload:
            row = payload[0]
            tp = row.get("training_params") if isinstance(row.get("training_params"), dict) else {}
            checkpoint_tag = str(tp.get("checkpoint_tag") or "")
            old_rank = _extract_rank_from_run_name(old) or -1
            new_rank = _extract_rank_from_run_name(new) or -1

            row["run_name"] = new
            if isinstance(row.get("notes"), str) and old_rank > 0 and new_rank > 0:
                row["notes"] = _replace_rank_in_text(row["notes"], old_rank=old_rank, new_rank=new_rank)
            if isinstance(tp, dict):
                tp["rank"] = new_rank if new_rank > 0 else tp.get("rank")
                if isinstance(tp.get("checkpoint_prefix"), str) and tp["checkpoint_prefix"].startswith(old):
                    tp["checkpoint_prefix"] = tp["checkpoint_prefix"].replace(old, new, 1)
            if isinstance(row.get("records_path"), str):
                row["records_path"] = str(row["records_path"]).replace(f"{old}.task{task_index}.jsonl", f"{new}.task{task_index}.jsonl")

            _write_json(dst_summary, payload)
            if src_summary.exists():
                src_summary.unlink()

        # Trainlog: rename only (content isn't used by analyzer).
        if src_trainlog.exists():
            _safe_replace_file(src_trainlog, dst_trainlog, overwrite=args.overwrite)

    # Update any per-task summary files under the same root.
    for sum_path in sorted(run_root.glob("task_*_summary*.json")):
        try:
            data = _load_json(sum_path)
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        changed = False
        for row in data:
            if not isinstance(row, dict):
                continue
            rn = str(row.get("run_name") or "")
            if rn in renames:
                new = renames[rn]
                old_rank = _extract_rank_from_run_name(rn) or -1
                new_rank = _extract_rank_from_run_name(new) or -1
                row["run_name"] = new
                if isinstance(row.get("notes"), str) and old_rank > 0 and new_rank > 0:
                    row["notes"] = _replace_rank_in_text(row["notes"], old_rank=old_rank, new_rank=new_rank)
                tp = row.get("training_params")
                if isinstance(tp, dict) and new_rank > 0:
                    tp["rank"] = new_rank
                    if isinstance(tp.get("checkpoint_prefix"), str) and tp["checkpoint_prefix"].startswith(rn):
                        tp["checkpoint_prefix"] = tp["checkpoint_prefix"].replace(rn, new, 1)
                if isinstance(row.get("records_path"), str):
                    # Replace basename only, leave directory string as-is.
                    row["records_path"] = str(row["records_path"]).replace(rn, new)
                changed = True
        if changed:
            _write_json(sum_path, data)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

