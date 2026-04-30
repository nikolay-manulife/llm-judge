"""
guardrails_parser.py — Parse guardrails.yaml and expose policies as plain text.
"""

from pathlib import Path
import yaml


def load_guardrails(path: str | Path) -> dict:
    """
    Load guardrails.yaml and return the parsed dict.
    Raises FileNotFoundError / yaml.YAMLError on bad input.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"guardrails.yaml not found: {path}")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_context(guardrails: dict, context_name: str = "default") -> dict:
    """Return a single context block (defaults to 'default')."""
    contexts = guardrails.get("contexts", {})
    if context_name not in contexts:
        available = list(contexts.keys())
        raise KeyError(
            f"Context '{context_name}' not found in guardrails. "
            f"Available: {available}"
        )
    return contexts[context_name]


def build_policy_summary(context: dict) -> str:
    """
    Extract the system_prompt from a context and return it as a
    clean string suitable for inclusion in a judge prompt.
    """
    system_prompt: str = context.get("system_prompt", "")
    name: str = context.get("name", "AI Assistant")
    description: str = context.get("description", "")

    header = f"GUARDRAILS FOR: {name}\n"
    if description:
        header += f"DESCRIPTION: {description}\n"
    header += "\n"
    return header + system_prompt.strip()
