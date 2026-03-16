from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


RUN_NAME_RE = re.compile(r"^(?P<prefix>.+)_t(?P<t>\d\d)_p(?P<p>\d\d)_m(?P<m>\d+)$", re.IGNORECASE)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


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


def _safe_replace(src: Path, dst: Path, *, overwrite: bool) -> None:
    if dst.exists():
        if overwrite:
            dst.unlink()
        else:
            raise FileExistsError(f"Refusing to overwrite {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.replace(dst)


def _ensure_unique_name(root: Path, *, desired: str, task_index: int, overwrite: bool) -> str:
    def exists(name: str) -> bool:
        return any(
            [
                (root / f"{name}.task{task_index}.jsonl").exists(),
                (root / f"{name}.summary.json").exists(),
                (root / f"{name}.trainlog.json").exists(),
            ]
        )

    if overwrite or not exists(desired):
        return desired

    m = RUN_NAME_RE.match(desired)
    if not m:
        return desired
    prefix = m.group("prefix")
    tail = f"_t{m.group('t')}_p{m.group('p')}_m{m.group('m')}"
    for i in range(2, 50):
        cand = f"{prefix}_v{i}{tail}"
        if not exists(cand):
            return cand
    raise RuntimeError(f"Could not find unique name for {desired}")


def _propose_eval_name(run_name: str, *, checkpoint_tag: str | None) -> str | None:
    """
    Remove an inserted conversion tag and replace it with `_eval`.

    Example:
      tinker_lora_..._r8_base_<tag>_t05_p07_m100  ->  tinker_lora_..._r8_base_eval_t05_p07_m100
    """
    m = RUN_NAME_RE.match(run_name)
    if not m:
        return None
    prefix = m.group("prefix")
    if checkpoint_tag and checkpoint_tag in prefix:
        prefix = prefix.replace(f"_{checkpoint_tag}", "")
    # Remove generic convert markers in prefix.
    prefix = re.sub(r"(_|-)converted\b", "", prefix, flags=re.IGNORECASE)
    prefix = re.sub(r"(_|-)convert\b", "", prefix, flags=re.IGNORECASE)
    # Add eval marker if not present.
    if not prefix.endswith("_eval") and "_eval_" not in prefix:
        prefix = f"{prefix}_eval"
    return f"{prefix}_t{m.group('t')}_p{m.group('p')}_m{m.group('m')}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean up confusing convert tags in local run names/files.")
    ap.add_argument("--root", type=Path, default=Path("tinker_runs_finetuned"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--only-model", default=None)
    ap.add_argument(
        "--rename-task-summaries",
        action="store_true",
        default=True,
        help="Also rename task summary filenames that include 'converted' -> 'eval'.",
    )
    args = ap.parse_args()

    root = args.root
    if not root.exists():
        raise SystemExit(f"Missing root: {root}")

    per_run_summaries = sorted(root.glob("*.summary.json"))
    if not per_run_summaries:
        print("No *.summary.json files found; nothing to do.")
        return 0

    renames: dict[str, str] = {}
    task_index_by_run: dict[str, int] = {}
    payload_by_run: dict[str, list[dict[str, Any]]] = {}

    for p in per_run_summaries:
        data = _load_json(p)
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            continue
        row = data[0]
        run_name = str(row.get("run_name") or "")
        if not run_name:
            continue
        model = str(row.get("model") or "")
        if args.only_model and model != args.only_model:
            continue

        tp = row.get("training_params") if isinstance(row.get("training_params"), dict) else {}
        checkpoint_tag = str(tp.get("checkpoint_tag") or "").strip() if isinstance(tp, dict) else ""

        if "convert" not in run_name.lower() and (checkpoint_tag and "convert" not in checkpoint_tag.lower()):
            continue

        proposed = _propose_eval_name(run_name, checkpoint_tag=checkpoint_tag or None)
        if not proposed or proposed == run_name:
            continue

        task_index = int(row.get("task_index") or 0)
        proposed = _ensure_unique_name(root, desired=proposed, task_index=task_index, overwrite=args.overwrite)

        renames[run_name] = proposed
        task_index_by_run[run_name] = task_index
        payload_by_run[run_name] = data

    if not renames:
        print("No convert-tagged runs detected in run_name fields.")

    # Optionally rename task summary files to remove confusing 'converted' in filenames.
    if args.rename_task_summaries:
        task_summary_files = sorted(root.glob("task_*_summary*converted*.json"))
        if task_summary_files:
            print("Planned task summary renames:")
            for p in task_summary_files:
                desired = p.name.replace("converted", "eval")
                dst = p.with_name(desired)
                if dst.exists() and not args.overwrite:
                    print(f"- skip (exists): {p.name} -> {dst.name}")
                else:
                    print(f"- {p.name} -> {dst.name}")

            if not args.dry_run:
                for p in task_summary_files:
                    dst = p.with_name(p.name.replace("converted", "eval"))
                    if dst.exists():
                        if args.overwrite:
                            dst.unlink()
                        else:
                            continue
                    p.replace(dst)

    print("Planned renames:")
    for old, new in sorted(renames.items()):
        print(f"- {old} -> {new}")

    if args.dry_run:
        return 0

    for old, new in renames.items():
        task_index = task_index_by_run.get(old, 0)

        src_jsonl = root / f"{old}.task{task_index}.jsonl"
        src_trainlog = root / f"{old}.trainlog.json"
        src_summary = root / f"{old}.summary.json"

        dst_jsonl = root / f"{new}.task{task_index}.jsonl"
        dst_trainlog = root / f"{new}.trainlog.json"
        dst_summary = root / f"{new}.summary.json"

        if src_jsonl.exists():
            tmp_fd, tmp_name = tempfile.mkstemp(prefix="rewrite_", suffix=".jsonl", dir=str(root))
            os.close(tmp_fd)
            tmp = Path(tmp_name)
            try:
                _stream_rewrite_jsonl_run_name(src_jsonl, tmp, old=old, new=new)
                _safe_replace(tmp, dst_jsonl, overwrite=args.overwrite)
                src_jsonl.unlink(missing_ok=True)
            finally:
                tmp.unlink(missing_ok=True)

        payload = payload_by_run.get(old)
        if payload:
            row = payload[0]
            row["run_name"] = new
            if isinstance(row.get("records_path"), str):
                row["records_path"] = str(row["records_path"]).replace(f"{old}.task{task_index}.jsonl", f"{new}.task{task_index}.jsonl")
            tp = row.get("training_params")
            if isinstance(tp, dict):
                if isinstance(tp.get("checkpoint_prefix"), str) and str(tp["checkpoint_prefix"]).startswith(old):
                    tp["checkpoint_prefix"] = str(tp["checkpoint_prefix"]).replace(old, new, 1)
            _write_json(dst_summary, payload)
            src_summary.unlink(missing_ok=True)

        if src_trainlog.exists():
            _safe_replace(src_trainlog, dst_trainlog, overwrite=args.overwrite)

    # Update per-task summaries too.
    for sum_path in sorted(root.glob("task_*_summary*.json")):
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
                row["run_name"] = new
                if isinstance(row.get("records_path"), str):
                    row["records_path"] = str(row["records_path"]).replace(rn, new)
                tp = row.get("training_params")
                if isinstance(tp, dict) and isinstance(tp.get("checkpoint_prefix"), str) and str(tp["checkpoint_prefix"]).startswith(rn):
                    tp["checkpoint_prefix"] = str(tp["checkpoint_prefix"]).replace(rn, new, 1)
                changed = True
        if changed:
            _write_json(sum_path, data)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
