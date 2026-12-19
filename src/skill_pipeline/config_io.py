"""Reading the project's JSON config files strictly. Used by training and profiling configs.

Every config file follows two rules:
    keys starting with '_' are comments and are ignored         ("_about": "...", "_steps": "...")
    a missing or unknown key is an error, not a silent default   (a typo would otherwise be ignored)
"""

from __future__ import annotations


def without_comments(section: dict) -> dict:
    """The section without its '_comment' keys."""
    return {k: v for k, v in section.items() if not k.startswith("_")}


def check_keys(where: str, given: dict, expected: list[str]) -> None:
    """Stop with a clear message if `given` misses a key of `expected` or has one that is not in it."""
    missing = set(expected) - set(given)
    unknown = set(given) - set(expected)
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
