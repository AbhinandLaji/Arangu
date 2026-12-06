#!/usr/bin/env python3
"""
Question loading utilities shared by run_questions.py and demo_app.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
QUESTIONS_DIR = PROJECT_ROOT / "questions"

_README_TEXT = """Accepted question file formats for questions_io.load_questions():

1. JSONL (.jsonl): one JSON object per line
   Required: "question"
   Optional: "id", "type", "reference_answer"
   Example:
   {"id": "q1", "question": "Which drum is used in Koodiyattam?", "type": "factual", "reference_answer": "Mizhavu"}

2. CSV (.csv): header row with column "question"
   Optional columns: "id", "type", "reference_answer"

3. Plain text (.txt): one question per non-empty line

Note: If "id" is omitted or empty, a stable ID is derived from SHA-256(question) ("q_<10-hex>").
"""


def ensure_questions_dir() -> Path:
    """Create questions/ and questions/README.txt if missing (never invents questions)."""
    QUESTIONS_DIR.mkdir(parents=True, exist_ok=True)
    readme = QUESTIONS_DIR / "README.txt"
    if not readme.exists():
        readme.write_text(_README_TEXT, encoding="utf-8")
    return QUESTIONS_DIR


def stable_question_id(question_text: str) -> str:
    digest = hashlib.sha256(question_text.strip().encode("utf-8")).hexdigest()[:10]
    return f"q_{digest}"


def _normalize_row(raw: dict[str, Any]) -> dict[str, Any]:
    q_text = str(raw.get("question") or "").strip()
    if not q_text:
        raise ValueError("Question entry is missing non-empty 'question' text.")
    qid = str(raw.get("id") or "").strip() or stable_question_id(q_text)
    out: dict[str, Any] = {"id": qid, "question": q_text}
    if raw.get("type") not in (None, ""):
        out["type"] = str(raw["type"]).strip()
    if raw.get("reference_answer") not in (None, ""):
        out["reference_answer"] = str(raw["reference_answer"]).strip()
    return out


def load_questions(path: str | Path) -> list[dict[str, Any]]:
    """Load questions from JSONL, CSV, or plain TXT into normalized dicts."""
    ensure_questions_dir()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Question file not found: {p}. Accepted formats: .jsonl (fields: id, question, optional type, "
            "reference_answer), .csv (columns: question[,id,type,reference_answer]), or .txt (one question per line)."
        )

    suffix = p.suffix.lower()
    items: list[dict[str, Any]] = []

    if suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            items.append(_normalize_row(json.loads(line)))
    elif suffix == ".csv":
        with open(p, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "question" not in reader.fieldnames:
                raise ValueError(f"CSV file {p} must contain a 'question' column.")
            for row in reader:
                if not str(row.get("question") or "").strip():
                    continue
                items.append(_normalize_row(row))
    elif suffix == ".txt":
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            items.append(_normalize_row({"question": s}))
    else:
        raise ValueError(
            f"Unsupported question file extension {suffix!r} for {p}. Accepted formats: .jsonl, .csv, .txt."
        )

    return items
