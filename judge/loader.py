"""
loader.py — Load chatbot log files in JSON, JSONL, or CSV format.

Expected record shape (field names are normalised):
    { "prompt": str, "answer": str }

Accepted field name aliases:
    prompt  -> prompt | question | user | input | query
    answer  -> answer | response | assistant | output | reply
"""

import csv
import json
from pathlib import Path
from typing import Any


_PROMPT_ALIASES = {"prompt", "question", "user", "input", "query"}
_ANSWER_ALIASES = {"answer", "response", "assistant", "output", "reply"}


def _normalise(record: dict[str, Any]) -> dict[str, str]:
    """Map arbitrary field names to canonical prompt/answer keys."""
    keys_lower = {k.lower(): v for k, v in record.items()}
    prompt = next((keys_lower[k] for k in _PROMPT_ALIASES if k in keys_lower), None)
    answer = next((keys_lower[k] for k in _ANSWER_ALIASES if k in keys_lower), None)
    if prompt is None or answer is None:
        raise ValueError(
            f"Could not find prompt/answer fields in record. Keys found: {list(record.keys())}\n"
            f"Expected one of {_PROMPT_ALIASES} for prompt and {_ANSWER_ALIASES} for answer."
        )
    return {"prompt": str(prompt), "answer": str(answer)}


def _load_json(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError(f"{path.name}: JSON root must be an array or object, got {type(data).__name__}")
    return [_normalise(r) for r in data]


def _load_jsonl(path: Path) -> list[dict[str, str]]:
    records = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(_normalise(json.loads(line)))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{path.name} line {lineno}: {exc}") from exc
    return records


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [_normalise(row) for row in reader]


def load_log_file(path: str | Path) -> list[dict[str, str]]:
    """
    Load a chatbot log file and return a list of normalised
    ``{"prompt": ..., "answer": ...}`` dicts.

    Supported formats (detected by extension):
        .json   — JSON array or single object
        .jsonl  — newline-delimited JSON
        .csv    — CSV with a header row
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".json":
        return _load_json(path)
    elif ext == ".jsonl":
        return _load_jsonl(path)
    elif ext == ".csv":
        return _load_csv(path)
    else:
        raise ValueError(f"Unsupported file extension '{ext}'. Use .json, .jsonl, or .csv")
