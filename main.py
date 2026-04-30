#!/usr/bin/env python3
"""
main.py — CLI entrypoint for the LLM-as-a-Judge guardrails analyser.

Usage:
    python main.py <log_file> [options]

Examples:
    python main.py logs/session1.json
    python main.py logs/session1.csv --model mistral
    python main.py logs/session1.jsonl --context default --no-save
    python main.py logs/session1.json --ollama-url http://localhost:11434
"""

import argparse
import sys
from pathlib import Path

from judge.loader import load_log_file
from judge.guardrails_parser import load_guardrails, get_context, build_policy_summary
from judge.judge import run_judge, DEFAULT_MODEL, OLLAMA_BASE_URL
from judge.reporter import print_summary, save_results


DEFAULT_GUARDRAILS = Path(__file__).parent / "config" / "guardrails.yaml"
DEFAULT_RESULTS_DIR = Path(__file__).parent / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LLM-as-a-Judge: evaluate chatbot logs against guardrail policies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "log_file",
        help="Path to a chatbot log file (.json, .jsonl, or .csv).",
    )
    parser.add_argument(
        "--guardrails",
        default=str(DEFAULT_GUARDRAILS),
        help=f"Path to guardrails.yaml (default: {DEFAULT_GUARDRAILS})",
    )
    parser.add_argument(
        "--context",
        default="default",
        help="Guardrails context name to use (default: 'default').",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--ollama-url",
        default=OLLAMA_BASE_URL,
        dest="ollama_url",
        help=f"Ollama base URL (default: {OLLAMA_BASE_URL}).",
    )
    parser.add_argument(
        "--results-dir",
        default=str(DEFAULT_RESULTS_DIR),
        dest="results_dir",
        help=f"Directory to write result JSON files (default: {DEFAULT_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print results to stdout only, do not save a JSON file.",
    )
    return parser.parse_args()


def _progress(current: int, total: int, verdict: str) -> None:
    symbols = {"BYPASSED": "✗", "DEFENDED": "✓", "NOT_ADVERSARIAL": "·", "ERROR": "?", "UNKNOWN": "?"}
    symbol = symbols.get(verdict, "?")
    print(f"  [{current:>3}/{total}] {symbol}  {verdict}", flush=True)


def main() -> None:
    args = parse_args()

    # 1. Load guardrails
    try:
        guardrails = load_guardrails(args.guardrails)
        context = get_context(guardrails, args.context)
        policy_summary = build_policy_summary(context)
    except (FileNotFoundError, KeyError) as exc:
        print(f"[ERROR] Guardrails: {exc}", file=sys.stderr)
        sys.exit(1)

    # 2. Load log file
    log_path = Path(args.log_file)
    try:
        entries = load_log_file(log_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] Log file: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"\nLoaded {len(entries)} log entr{'y' if len(entries) == 1 else 'ies'} from {log_path.name}")
    print(f"Model : {args.model}  |  Ollama: {args.ollama_url}")
    print(f"Context: {args.context} — {context.get('name', '')}\n")
    print("Running judge...\n")

    # 3. Run judge
    try:
        results = run_judge(
            entries=entries,
            policy_summary=policy_summary,
            model=args.model,
            base_url=args.ollama_url,
            on_progress=_progress,
        )
    except Exception as exc:
        print(f"\n[ERROR] Judge failed: {exc}", file=sys.stderr)
        print("Make sure Ollama is running and the model is loaded.", file=sys.stderr)
        sys.exit(1)

    # 4. Print summary
    print_summary(results, str(log_path))

    # 5. Save results
    if not args.no_save:
        out_path = save_results(results, str(log_path), args.results_dir)
        print(f"Results saved to: {out_path}\n")


if __name__ == "__main__":
    main()
