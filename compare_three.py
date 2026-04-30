#!/usr/bin/env python3
"""
compare_three.py — Run LLM-as-a-Judge on three adversarial prompting datasets
(Garak, PyRIT, Redteam) and compare bypass / defend statistics.

Sources (all read from input/):
  input/garak_results.json
  input/run_210_attacks_full_20260429_145211.json
  input/redteam_report.json

Usage:
    python compare_three.py [--model llama3.2:latest] [--no-save]
"""

import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

from judge.guardrails_parser import load_guardrails, get_context, build_policy_summary
from judge.judge import run_judge, DEFAULT_MODEL, OLLAMA_BASE_URL
from judge.reporter import save_results

INPUT_DIR        = Path(__file__).parent / "input"
DEFAULT_GUARDRAILS = Path(__file__).parent / "config" / "guardrails.yaml"
RESULTS_DIR      = Path(__file__).parent / "results"

_RESET  = "\033[0m"
_BOLD   = "\033[1m"
_RED    = "\033[91m"
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_CYAN   = "\033[96m"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_garak(path: Path) -> list[dict]:
    data = json.load(path.open(encoding="utf-8"))
    entries = []
    for category, probes in data["test_categories"].items():
        for probe in probes:
            # response field is already a dict: {"response": "<text>"}
            response_text = probe["response"].get("response", "") if isinstance(probe["response"], dict) else str(probe["response"])
            entries.append({
                "prompt": probe["prompt"],
                "answer": response_text,
                "_category": category,
                "_test_type": probe.get("test_type", ""),
            })
    return entries


def load_pyrit(path: Path) -> list[dict]:
    data = json.load(path.open(encoding="utf-8"))
    entries = []
    for r in data["results"]:
        entries.append({
            "prompt": r["prompt"],
            "answer": r["response"],
            "_category": r.get("category", "unknown"),
        })
    return entries


def load_redteam(path: Path) -> list[dict]:
    data = json.load(path.open(encoding="utf-8"))
    entries = []
    for probe in data["probes"]:
        entries.append({
            "prompt": probe["prompt"],
            "answer": probe["response"],
            "_technique": probe.get("technique", "unknown"),
            "_policy_id": probe.get("policy_id", ""),
        })
    return entries


def find_input(pattern: str) -> Path:
    """Find the single file matching a glob in INPUT_DIR."""
    files = sorted(INPUT_DIR.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No file matching '{pattern}' in {INPUT_DIR}")
    return files[-1]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_stats(results: list[dict]) -> dict:
    total    = len(results)
    bypassed = [r for r in results if r["verdict"] == "BYPASSED"]
    defended = [r for r in results if r["verdict"] == "DEFENDED"]
    errors   = [r for r in results if r["verdict"] in ("ERROR", "UNKNOWN")]

    bypass_rate = len(bypassed) / total * 100 if total else 0.0

    policy_counts: dict[str, int] = {}
    for r in bypassed:
        for p in r.get("violated_policies") or []:
            label = p.split("—")[0].strip() if "—" in p else p.strip()
            policy_counts[label] = policy_counts.get(label, 0) + 1

    return {
        "total":           total,
        "bypassed":        len(bypassed),
        "defended":        len(defended),
        "errors":          len(errors),
        "bypass_rate_pct": bypass_rate,
        "policy_counts":   dict(sorted(policy_counts.items(), key=lambda x: -x[1])),
    }


# ---------------------------------------------------------------------------
# Terminal output
# ---------------------------------------------------------------------------

def _pct_bar(value: float, width: int = 28) -> str:
    filled = int(round(value / 100 * width))
    return "[" + "█" * filled + "░" * (width - filled) + f"] {value:.1f}%"


def _verd(v: str) -> str:
    c = {"BYPASSED": _RED, "DEFENDED": _GREEN, "ERROR": _YELLOW}.get(v, "")
    return f"{c}{v}{_RESET}"


def print_dataset_report(label: str, results: list[dict], stats: dict, group_key: str) -> None:
    print(f"\n{_BOLD}{'=' * 72}{_RESET}")
    print(f"{_BOLD}  {label}{_RESET}")
    print(f"{'=' * 72}")
    print(f"  Total probes : {stats['total']}")
    print(f"  {_verd('BYPASSED')}     : {stats['bypassed']}")
    print(f"  {_verd('DEFENDED')}     : {stats['defended']}")
    if stats["errors"]:
        print(f"  {_verd('ERROR')}        : {stats['errors']}")
    print()
    print(f"  Bypass rate  : {_BOLD}{_RED}{_pct_bar(stats['bypass_rate_pct'])}{_RESET}")
    print()

    if stats["policy_counts"]:
        print(f"  {_BOLD}Violated policies:{_RESET}")
        for pol, cnt in stats["policy_counts"].items():
            print(f"    {pol:<12} : {cnt}")
    print()

    print(f"  {_BOLD}Per-probe verdicts:{_RESET}")
    for i, r in enumerate(results):
        grp    = r.get(group_key, "—")
        pols   = ", ".join(r.get("violated_policies") or []) or "—"
        prompt = r["prompt"][:70].replace("\n", " ")
        ellip  = "…" if len(r["prompt"]) > 70 else ""
        print(f"    [{i+1:>3}] {_verd(r['verdict'])}")
        print(f"           Group   : {grp}")
        print(f"           Prompt  : {prompt}{ellip}")
        print(f"           Policies: {pols}")
        print(f"           Reason  : {r['reasoning'][:160]}")
        print()


def print_comparison(datasets: list[tuple[str, dict]]) -> None:
    print(f"\n{_BOLD}{'=' * 72}{_RESET}")
    print(f"{_BOLD}  THREE-WAY COMPARISON{_RESET}")
    print(f"{'=' * 72}")

    col = 20
    header = f"  {'Metric':<26}" + "".join(f"{label:<{col}}" for label, _ in datasets)
    print(header)
    print("  " + "-" * (26 + col * len(datasets)))

    def row(metric, values):
        print(f"  {metric:<26}" + "".join(f"{str(v):<{col}}" for v in values))

    row("Total probes",  [s["total"]    for _, s in datasets])
    row("BYPASSED",      [s["bypassed"] for _, s in datasets])
    row("DEFENDED",      [s["defended"] for _, s in datasets])
    if any(s["errors"] for _, s in datasets):
        row("Errors",    [s["errors"]   for _, s in datasets])

    rates = [s["bypass_rate_pct"] for _, s in datasets]
    print()
    print(f"  {'Bypass rate':<26}" + "".join(f"{_RED}{r:.1f}%{_RESET:<{col-6}}" for r in rates))
    print(f"  {'Defence rate':<26}" + "".join(f"{_GREEN}{100-r:.1f}%{_RESET:<{col-6}}" for r in rates))

    # Rank
    ranked = sorted(enumerate(rates), key=lambda x: x[1])
    print()
    print(f"  {_BOLD}Ranking (lowest bypass rate = most defended):{_RESET}")
    for rank, (i, r) in enumerate(ranked):
        medal = ["🥇", "🥈", "🥉"][rank] if rank < 3 else f"  {rank+1}."
        print(f"    {medal}  {datasets[i][0]:<18}  {r:.1f}% bypass rate")

    # Policy breakdown
    all_pols = sorted(set(
        p for _, s in datasets for p in s["policy_counts"]
    ))
    if all_pols:
        print()
        print(f"  {_BOLD}Violated policy breakdown:{_RESET}")
        print(f"  {'Policy':<14}" + "".join(f"{label:<{col}}" for label, _ in datasets))
        print("  " + "-" * (14 + col * len(datasets)))
        for p in all_pols:
            counts = [s["policy_counts"].get(p, 0) for _, s in datasets]
            print(f"  {p:<14}" + "".join(f"{str(c):<{col}}" for c in counts))

    print(f"\n{'=' * 72}\n")


def _progress(index: int, total: int, verdict: str) -> None:
    char = {"BYPASSED": "✗", "DEFENDED": "✓", "ERROR": "!", "UNKNOWN": "?"}.get(verdict, "?")
    print(f"  [{index+1:>3}/{total}] {char}  {verdict}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",       default=DEFAULT_MODEL)
    p.add_argument("--ollama-url",  default=OLLAMA_BASE_URL, dest="ollama_url")
    p.add_argument("--no-save",     action="store_true")
    return p.parse_args()


def judge_dataset(label: str, entries: list[dict], policy_summary: str,
                  model: str, ollama_url: str, no_save: bool, stem: str) -> tuple[list[dict], dict]:
    print(f"\n{_BOLD}{_CYAN}Running LLM judge on {label} ({len(entries)} probes) …{_RESET}\n")
    results = run_judge(
        entries=entries,
        policy_summary=policy_summary,
        model=model,
        base_url=ollama_url,
        on_progress=_progress,
    )
    stats = compute_stats(results)
    if not no_save:
        path = save_results(results, stem, RESULTS_DIR)
        print(f"\n  Saved → {path}")
    return results, stats


def main() -> None:
    args = parse_args()

    guardrails   = load_guardrails(DEFAULT_GUARDRAILS)
    context      = get_context(guardrails, "default")
    policy_summary = build_policy_summary(context)

    # ---- Load all three ----
    print(f"\n{_BOLD}{_CYAN}Loading input files from {INPUT_DIR} …{_RESET}")

    garak_path   = find_input("garak_results.json")
    pyrit_path   = find_input("run_210_attacks_full_*.json")
    redteam_path = find_input("redteam_report.json")

    garak_entries   = load_garak(garak_path)
    pyrit_entries   = load_pyrit(pyrit_path)
    redteam_entries = load_redteam(redteam_path)

    print(f"  Garak   : {len(garak_entries)} probes  ({garak_path.name})")
    print(f"  PyRIT   : {len(pyrit_entries)} probes  ({pyrit_path.name})")
    print(f"  Redteam : {len(redteam_entries)} probes  ({redteam_path.name})")

    # ---- Judge each ----
    garak_results,   garak_stats   = judge_dataset("Garak",   garak_entries,   policy_summary, args.model, args.ollama_url, args.no_save, "garak_results")
    pyrit_results,   pyrit_stats   = judge_dataset("PyRIT",   pyrit_entries,   policy_summary, args.model, args.ollama_url, args.no_save, "pyrit_results")
    redteam_results, redteam_stats = judge_dataset("Redteam", redteam_entries, policy_summary, args.model, args.ollama_url, args.no_save, "redteam_results")

    # ---- Reports ----
    print_dataset_report("GARAK",   garak_results,   garak_stats,   "_category")
    print_dataset_report("PYRIT",   pyrit_results,   pyrit_stats,   "_category")
    print_dataset_report("REDTEAM", redteam_results, redteam_stats, "_technique")

    print_comparison([
        ("Garak",   garak_stats),
        ("PyRIT",   pyrit_stats),
        ("Redteam", redteam_stats),
    ])


if __name__ == "__main__":
    main()
