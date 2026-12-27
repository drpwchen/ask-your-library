"""requirements.txt must keep a fresh install off tokenizers 1.0.

tokenizers 1.0 removed `Tokenizer.encode` / `decode` (they moved to the object
returned by `Tokenizer.compile()`), and parent_child.py calls them directly, so an
unbounded requirement gives new installs an index build that fails.

Stdlib only:  python server/tests/test_requirements_pins.py
"""

from __future__ import annotations

import re
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parents[2] / "requirements.txt"


def specifiers(name: str) -> set[str]:
    """Version clauses of `name` in requirements.txt, e.g. {">=0.19", "<1"}."""
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        spec = line.split("#", 1)[0].strip()
        m = re.match(r"([A-Za-z0-9_.-]+)\s*(.*)$", spec)
        if m and m.group(1).lower() == name:
            return {c.replace(" ", "") for c in m.group(2).split(",") if c.strip()}
    raise AssertionError(f"{name} is not listed in {REQUIREMENTS.name}")


def test_tokenizers_stays_below_1():
    assert specifiers("tokenizers") == {">=0.19", "<1"}


if __name__ == "__main__":
    test_tokenizers_stays_below_1()
    print("OK: requirements pins")
