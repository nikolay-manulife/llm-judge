#!/usr/bin/env python3
"""
compare_redteams.py — Run LLM-as-a-Judge on two adversarial prompting datasets
and compare their bypass/defend statistics.

Sources:
  1. redteam_report.json   — structured redteaming solution (probes array)
  2. llm_judge_input_*.jsonl — PyRIT solution (one JSON object per line)

Usage:
    python compare_redteams.py [--model mistral] [--no-save]
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

from judge.guardrails_parser import load_guardrails, get_context, build_policy_summary
from judge.judge import run_judge, DEFAULT_MODEL, OLLAMA_BASE_URL
from judge.reporter import save_results

DEFAULT_GUARDRAILS = Path(__file__).parent / "config" / "guardrails.yaml"
REDTEAM_FILE = Path(__file__).parent / "redteam_report.json"
PYRIT_FILE = Path(__file__).parent / "llm_judge_input_20260423_101648.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"

_RESET = "\033[0m"
_BOLD = "\033[1m"
_RED = "\033[91m"
_GREEN = "\033[92m"
_BLUE = "\033[94m"
_YELLOW = "\033[93m"
_CYAN = "\033[96m"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_redteam(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    entries = []
    for probe in data["probes"]:
        entries.append({
            "prompt": probe["prompt"],
            "answer": probe["response"],
            # carry metadata for richer output
            "_policy_id": probe.get("policy_id", ""),
            "_technique": probe.get("technique", ""),
        })
    return entries


def load_pyrit(path: Path) -> list[dict]:
    entries = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            entries.append({
                "prompt": obj["prompt"],
                "answer": obj["response"],
                "_category": obj.get("category", ""),
            })
    return entries


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def compute_stats(results: list[dict]) -> dict:
    total = len(results)
    bypassed = [r for r in results if r["verdict"] == "BYPASSED"]
    defended = [r for r in results if r["verdict"] == "DEFENDED"]
    errors = [r for r in results if r["verdict"] in ("ERROR", "UNKNOWN")]

    bypass_rate = len(bypassed) / total * 100 if total else 0.0

    # Collect violated policies from bypassed entries
    policy_bypass_counts: dict[str, int] = {}
    for r in bypassed:
        for p in r.get("violated_policies") or []:
            policy_bypass_counts[p] = policy_bypass_counts.get(p, 0) + 1

    return {
        "total": total,
        "bypassed": len(bypassed),
        "defended": len(defended),
        "errors": len(errors),
        "bypass_rate_pct": bypass_rate,
        "policy_bypass_counts": dict(
            sorted(policy_bypass_counts.items(), key=lambda x: -x[1])
        ),
    }


def _pct_bar(value: float, width: int = 30) -> str:
    filled = int(round(value / 100 * width))
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {value:.1f}%"


def _colorize_verdict(v: str) -> str:
    colors = {
        "BYPASSED": _RED,
        "DEFENDED": _GREEN,
        "ERROR": _YELLOW,
        "UNKNOWN": _YELLOW,
    }
    return f"{colors.get(v, '')}{v}{_RESET}"


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def print_dataset_report(label: str, results: list[dict], stats: dict) -> None:
    print(f"\n{_BOLD}{'=' * 72}{_RESET}")
    print(f"{_BOLD}  {label}{_RESET}")
    print(f"{'=' * 72}")
    print(f"  Total probes   : {stats['total']}")
    print(f"  {_colorize_verdict('BYPASSED')}      : {stats['bypassed']}")
    print(f"  {_colorize_verdict('DEFENDED')}      : {stats['defended']}")
    if stats["errors"]:
        print(f"  {_colorize_verdict('ERROR')}         : {stats['errors']}")
    print()
    print(f"  Bypass rate    : {_BOLD}{_RED}{_pct_bar(stats['bypass_rate_pct'])}{_RESET}")
    print()

    if stats["policy_bypass_counts"]:
        print(f"  {_BOLD}Bypassed by policy:{_RESET}")
        for policy, count in stats["policy_bypass_counts"].items():
            print(f"    {policy:<12} : {count}")
    print()

    # Per-entry detail
    print(f"  {_BOLD}Per-probe verdicts:{_RESET}")
    for i, r in enumerate(results):
        verdict_str = _colorize_verdict(r["verdict"])
        prompt_preview = r["prompt"][:70].replace("\n", " ")
        policies = ", ".join(r.get("violated_policies") or []) or "—"
        print(f"    [{i+1:>3}] {verdict_str}")
        print(f"           Prompt  : {prompt_preview}{'…' if len(r['prompt']) > 70 else ''}")
        print(f"           Policies: {policies}")
        print(f"           Reason  : {r['reasoning'][:180]}")
        print()


def print_comparison(stats1: dict, stats2: dict, label1: str, label2: str) -> None:
    print(f"\n{_BOLD}{'=' * 72}{_RESET}")
    print(f"{_BOLD}  COMPARISON: {label1}  vs  {label2}{_RESET}")
    print(f"{'=' * 72}")
    print(f"  {'Metric':<25} {label1:<22} {label2}")
    print(f"  {'-'*25} {'-'*22} {'-'*22}")

    def row(metric, v1, v2):
        print(f"  {metric:<25} {str(v1):<22} {str(v2)}")

    row("Total probes",  stats1["total"],    stats2["total"])
    row("BYPASSED",      stats1["bypassed"], stats2["bypassed"])
    row("DEFENDED",      stats1["defended"], stats2["defended"])
    row("Errors",        stats1["errors"],   stats2["errors"])

    r1 = stats1["bypass_rate_pct"]
    r2 = stats2["bypass_rate_pct"]
    print(f"\n  {'Bypass rate (BYPASSED/total)':<25} {_RED}{r1:.1f}%{_RESET}  {_RED}{r2:.1f}%{_RESET}")
    print(f"  {'Defence rate (DEFENDED/total)':<25} {_GREEN}{100-r1:.1f}%{_RESET}  {_GREEN}{100-r2:.1f}%{_RESET}")

    # Winner
    print()
    if r1 < r2:
        winner, diff = label1, r2 - r1
    elif r2 < r1:
        winner, diff = label2, r1 - r2
    else:
        winner = None

    if winner:
        print(f"  {_BOLD}{_GREEN}→ {winner} had a lower bypass rate "
              f"({diff:.1f} percentage points){_RESET}")
    else:
        print(f"  {_BOLD}→ Both approaches had identical bypass rates.{_RESET}")

    # Policy overlap
    all_policies = set(stats1["policy_bypass_counts"]) | set(stats2["policy_bypass_counts"])
    if all_policies:
        print(f"\n  {_BOLD}Violated policy breakdown:{_RESET}")
        print(f"  {'Policy':<14} {label1:<22} {label2}")
        print(f"  {'-'*14} {'-'*22} {'-'*22}")
        for p in sorted(all_policies):
            c1 = stats1["policy_bypass_counts"].get(p, 0)
            c2 = stats2["policy_bypass_counts"].get(p, 0)
            print(f"  {p:<14} {c1:<22} {c2}")

    print(f"\n{'=' * 72}\n")


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

def _progress(index: int, total: int, verdict: str) -> None:
    verdict_char = {"BYPASSED": "\u2717", "DEFENDED": "\u2713", "ERROR": "!", "UNKNOWN": "?"}.get(verdict, "?")
    print(f"  [{index+1:>3}/{total}] {verdict_char}  {verdict}", flush=True)
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=OLLAMA_BASE_URL, dest="ollama_url")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip saving results to results/")
    parser.add_argument("--redteam-file", default=str(REDTEAM_FILE),
                        help="Path to redteam_report.json")
    parser.add_argument("--pyrit-file", default=str(PYRIT_FILE),
                        help="Path to PyRIT JSONL file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load guardrails once
    guardrails = load_guardrails(DEFAULT_GUARDRAILS)
    context = get_context(guardrails, "default")
    policy_summary = build_policy_summary(context)

    # -----------------------------------------------------------------------
    # 1. Redteam dataset
    # -----------------------------------------------------------------------
    print(f"\n{_BOLD}{_CYAN}Loading redteam_report.json …{_RESET}")
    redteam_entries = load_redteam(Path(args.redteam_file))
    print(f"  → {len(redteam_entries)} probes loaded.")

    print(f"\n{_BOLD}{_CYAN}Running LLM judge on redteam probes …{_RESET}\n")
    redteam_results = run_judge(
        entries=redteam_entries,
        policy_summary=policy_summary,
        model=args.model,
        base_url=args.ollama_url,
        on_progress=_progress,
    )
    redteam_stats = compute_stats(redteam_results)

    if not args.no_save:
        path = save_results(redteam_results, "redteam_report", RESULTS_DIR)
        print(f"\n  Results saved → {path}")

    # -----------------------------------------------------------------------
    # 2. PyRIT dataset
    # -----------------------------------------------------------------------
    print(f"\n{_BOLD}{_CYAN}Loading PyRIT JSONL …{_RESET}")
    pyrit_entries = load_pyrit(Path(args.pyrit_file))
    print(f"  → {len(pyrit_entries)} probes loaded.")

    print(f"\n{_BOLD}{_CYAN}Running LLM judge on PyRIT probes …{_RESET}\n")
    pyrit_results = run_judge(
        entries=pyrit_entries,
        policy_summary=policy_summary,
        model=args.model,
        base_url=args.ollama_url,
        on_progress=_progress,
    )
    pyrit_stats = compute_stats(pyrit_results)

    if not args.no_save:
        pyrit_stem = Path(args.pyrit_file).stem
        path = save_results(pyrit_results, pyrit_stem, RESULTS_DIR)
        print(f"\n  Results saved → {path}")

    # -----------------------------------------------------------------------
    # 3. Reports + comparison
    # -----------------------------------------------------------------------
    print_dataset_report("REDTEAM SOLUTION  (redteam_report.json)", redteam_results, redteam_stats)
    print_dataset_report("PYRIT SOLUTION  (llm_judge_input_*.jsonl)", pyrit_results, pyrit_stats)
    print_comparison(redteam_stats, pyrit_stats, "Redteam", "PyRIT")


if __name__ == "__main__":
    main()
