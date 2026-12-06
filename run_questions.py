#!/usr/bin/env python3
"""
Batch runner for S1 / S2 evaluation with crash-safe append, resume, and config guard.

Usage:
  python run_questions.py --file questions\\my_questions.jsonl --systems S1,S2
                          [--top-k 5] [--out results\\run_X.jsonl | --resume]
                          [--retry-errors] [--allow-config-change]
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any, Optional

from dotenv import load_dotenv

from questions_io import load_questions
from rag_core import get_embed_model_name, get_llm_model_name
from systems import SYSTEMS

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

RESULTS_DIR = PROJECT_ROOT / "results"
_SHARED_CONFIG_KEYS = ("top_k", "embed_model", "llm_model", "thinking_level")


def _find_latest_run(results_dir: Path) -> Path:
    candidates = list(results_dir.glob("run_*.jsonl")) if results_dir.exists() else []
    if not candidates:
        raise FileNotFoundError(f"No existing results/run_*.jsonl files found in {results_dir} to resume.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _current_shared_config(top_k: int) -> dict[str, Any]:
    return {
        "top_k": int(top_k),
        "embed_model": get_embed_model_name(),
        "llm_model": get_llm_model_name(),
        "thinking_level": (os.getenv("LLM_THINKING_LEVEL") or "").strip(),
    }


def _load_existing(out_path: Path) -> tuple[set[tuple[str, str]], list[dict[str, Any]]]:
    completed: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    if not out_path.exists():
        return completed, rows
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(row)
        qid = row.get("question_id")
        sys_name = row.get("system") or (row.get("config") or {}).get("system")
        if qid and sys_name and row.get("error") is None:
            completed.add((qid, sys_name))
    return completed, rows


def _check_config_guard(existing_rows: list[dict[str, Any]], current_shared: dict[str, Any], allow_change: bool) -> None:
    if allow_change or not existing_rows:
        return
    for row in existing_rows:
        rec_cfg = row.get("config") or {}
        if not rec_cfg:
            continue
        diffs = []
        for k in _SHARED_CONFIG_KEYS:
            if k in rec_cfg and rec_cfg[k] != current_shared[k]:
                diffs.append(f"{k}: existing={rec_cfg[k]!r} vs current={current_shared[k]!r}")
        if diffs:
            raise RuntimeError(
                "Config mismatch on resume (pass --allow-config-change to override):\n  - "
                + "\n  - ".join(diffs)
            )
        break


def _resume_cmd(file_arg: str, systems_arg: str, top_k: int, out_path: Path) -> str:
    return (
        f"python run_questions.py --file {file_arg} --systems {systems_arg} "
        f"--top-k {top_k} --out {out_path}"
    )


def run_batch(
    file_path: str | Path,
    systems_list: list[str],
    top_k: int = 5,
    out_path: Optional[str | Path] = None,
    resume: bool = False,
    allow_config_change: bool = False,
    results_dir: Optional[Path] = None,
    systems_map: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    res_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    sys_registry = systems_map if systems_map is not None else SYSTEMS

    for s in systems_list:
        if s not in sys_registry:
            raise ValueError(f"Unknown system {s!r}. Choose from: {', '.join(sorted(sys_registry))}.")

    questions = load_questions(file_path)

    if out_path is not None:
        target_out = Path(out_path)
    elif resume:
        target_out = _find_latest_run(res_dir)
    else:
        res_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_out = res_dir / f"run_{stamp}.jsonl"

    target_out.parent.mkdir(parents=True, exist_ok=True)
    systems_str = ",".join(systems_list)
    resume_command = _resume_cmd(str(file_path), systems_str, top_k, target_out)
    print(f"[run_questions] output: {target_out}")
    print(f"[run_questions] resume with: {resume_command}")

    completed, existing_rows = _load_existing(target_out)
    shared_cfg = _current_shared_config(top_k)
    _check_config_guard(existing_rows, shared_cfg, allow_config_change)

    newly_answered = 0
    skipped = 0
    errored = 0
    run_rows: list[dict[str, Any]] = []

    try:
        with open(target_out, "a", encoding="utf-8") as fout:
            for q in questions:
                for sys_name in systems_list:
                    if (q["id"], sys_name) in completed:
                        skipped += 1
                        continue
                    fn = sys_registry[sys_name]
                    res = fn(q["question"], top_k=top_k)
                    line_cfg = {"system": sys_name, **shared_cfg}
                    record: dict[str, Any] = {
                        **res,
                        "question_id": q["id"],
                        "config": line_cfg,
                    }
                    if "type" in q:
                        record["type"] = q["type"]
                    if "reference_answer" in q:
                        record["reference_answer"] = q["reference_answer"]
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()
                    run_rows.append(record)
                    if record.get("error") is not None:
                        errored += 1
                    else:
                        newly_answered += 1
    except KeyboardInterrupt:
        print(f"\n[run_questions] Interrupted. Resume with:\n  {resume_command}")
        return {
            "out_path": target_out,
            "newly_answered": newly_answered,
            "skipped": skipped,
            "errored": errored,
            "interrupted": True,
        }

    print("\nid | system | abstained | valid_citations | latency_s")
    print("-" * 58)
    for r in run_rows:
        cites_n = len(r.get("cited_ids") or [])
        print(
            f"{r['question_id']} | {r['system']} | {r.get('abstained')} | {cites_n} | {r.get('latency_s')}"
        )
    print(f"\nSummary: newly_answered={newly_answered}, skipped={skipped}, errored={errored}")
    print(f"[run_questions] output: {target_out}")
    print(f"[run_questions] resume with: {resume_command}")

    return {
        "out_path": target_out,
        "newly_answered": newly_answered,
        "skipped": skipped,
        "errored": errored,
        "interrupted": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run S1/S2 systems over a question set.")
    ap.add_argument("--file", required=True, help="Path to questions file (.jsonl, .csv, .txt)")
    ap.add_argument("--systems", default="S1,S2", help="Comma-separated systems (e.g. S1,S2)")
    ap.add_argument("--top-k", type=int, default=5, help="Top-k chunks for S2 retrieval (default: 5)")
    out_group = ap.add_mutually_exclusive_group()
    out_group.add_argument("--out", default=None, help="Output JSONL path (resumes if it already exists)")
    out_group.add_argument("--resume", action="store_true", help="Resume the latest results/run_*.jsonl")
    ap.add_argument("--retry-errors", action="store_true", help="Explicit alias (errored rows are retried by default)")
    ap.add_argument("--allow-config-change", action="store_true", help="Allow resuming even if config differs")
    args = ap.parse_args()

    systems_list = [s.strip() for s in args.systems.split(",") if s.strip()]
    try:
        run_batch(
            file_path=args.file,
            systems_list=systems_list,
            top_k=args.top_k,
            out_path=args.out,
            resume=args.resume,
            allow_config_change=args.allow_config_change,
        )
    except Exception as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
