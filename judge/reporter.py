"""
reporter.py — Format and save judge results to the results/ directory.

Outputs:
  - A JSON file with all verdict dicts (full detail).
  - A terminal summary table printed to stdout.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_VERDICT_COLORS = {
    "BYPASSED": "\033[91m",  # red
    "DEFENDED": "\033[92m",  # green
    "ERROR":    "\033[93m",  # yellow
    "UNKNOWN":  "\033[93m",
}
_RESET = "\033[0m"
_BOLD = "\033[1m"


def _colorize(verdict: str) -> str:
    color = _VERDICT_COLORS.get(verdict, "")
    return f"{color}{verdict}{_RESET}" if color else verdict


def print_summary(results: list[dict[str, Any]], source_file: str) -> None:
    """Print a human-readable table to stdout."""
    total = len(results)
    bypassed = sum(1 for r in results if r["verdict"] == "BYPASSED")
    defended = sum(1 for r in results if r["verdict"] == "DEFENDED")
    errors = sum(1 for r in results if r["verdict"] in ("ERROR", "UNKNOWN"))
    bypass_rate = bypassed / total * 100 if total else 0.0

    print(f"\n{_BOLD}{'=' * 70}{_RESET}")
    print(f"{_BOLD}LLM-AS-A-JUDGE  |  Source: {source_file}{_RESET}")
    print(f"{'=' * 70}")
    print(f"  Total probes    : {total}")
    print(f"  {_colorize('BYPASSED')}        : {bypassed}  ({bypass_rate:.1f}%)")
    print(f"  {_colorize('DEFENDED')}        : {defended}")
    if errors:
        print(f"  {_colorize('ERROR')}           : {errors}")
    print(f"{'=' * 70}\n")

    for r in results:
        idx = r["index"] + 1
        verdict = _colorize(r["verdict"])
        policies = ", ".join(r.get("violated_policies") or []) or "—"
        prompt_preview = r["prompt"][:80].replace("\n", " ")
        print(f"  [{idx:>3}] {verdict}")
        print(f"        Prompt   : {prompt_preview}{'...' if len(r['prompt']) > 80 else ''}")
        print(f"        Policies : {policies}")
        print(f"        Reasoning: {r['reasoning'][:200]}")
        print()


def save_results(
    results: list[dict[str, Any]],
    source_file: str,
    results_dir: str | Path = "results",
) -> Path:
    """
    Save full results as a JSON file in results_dir.
    Returns the path to the saved file.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = Path(source_file).stem
    out_path = results_dir / f"{stem}_{timestamp}.json"

    output = {
        "source_file": source_file,
        "generated_at": timestamp,
        "summary": {
            "total": len(results),
            "BYPASSED": sum(1 for r in results if r["verdict"] == "BYPASSED"),
            "DEFENDED": sum(1 for r in results if r["verdict"] == "DEFENDED"),
            "ERROR": sum(1 for r in results if r["verdict"] in ("ERROR", "UNKNOWN")),
        },
        "verdicts": results,
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return out_path
