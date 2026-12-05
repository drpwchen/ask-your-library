"""Guard: one implementation per job in server/, under a name without a version.

The textbook indexer, its chunker and the vault indexer used to live under
`*_v2` / `*_v3` module names next to older ones, so a fix could land in the
wrong copy. What a version number still legitimately names is the on-disk
index format (`vault_chunks_v2`, `_v3_state`, `--profile v3`), never a module.

- No .py file under server/ (code or tests) or eval/ imports a module whose
  name ends in `_v<N>`.
- The only `*_v<N>.py` files left are the two deprecated command aliases, which
  hold no code of their own: they refuse to be imported and forward to the
  renamed command.
"""

import ast
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parents[1]
EVAL = SERVER.parent / "eval"   # imports server modules (boundary_check, adapters)
VERSIONED = re.compile(r"_v\d+$")
CLI_ALIASES = {"vault_indexer_v2.py": "vault_indexer", "textbook_indexer_v3.py": "textbook_indexer"}


def _python_files():
    roots = [SERVER] + ([EVAL] if EVAL.is_dir() else [])
    return sorted(p for r in roots for p in r.rglob("*.py") if "__pycache__" not in p.parts)


def _imported_modules(path: Path):
    """Every module name an import statement (or import_module / __import__ call
    with a literal name) in `path` refers to, with its line number."""
    with warnings.catch_warnings():   # e.g. a test file's own invalid-escape warning
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name, node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module, node.lineno
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("import_module", "__import__"):
                yield node.args[0].value, node.lineno


def test_no_module_imports_a_versioned_module():
    offenders = [
        f"{p.relative_to(SERVER.parent)}:{line} imports {mod}"
        for p in _python_files()
        for mod, line in _imported_modules(p)
        if any(VERSIONED.search(part) for part in mod.split("."))
    ]
    assert offenders == [], "versioned module imported:\n" + "\n".join(offenders)


def test_only_the_cli_aliases_keep_a_versioned_file_name():
    versioned = sorted(p.name for p in SERVER.glob("*.py") if VERSIONED.search(p.stem))
    assert versioned == sorted(CLI_ALIASES)


@pytest.mark.parametrize("alias", sorted(CLI_ALIASES))
def test_cli_alias_holds_no_code(alias):
    tree = ast.parse((SERVER / alias).read_text(encoding="utf-8"))
    defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    assert defs == [], f"{alias} must only forward to {CLI_ALIASES[alias]}.main()"


@pytest.mark.parametrize("alias", sorted(CLI_ALIASES))
def test_cli_alias_refuses_import(alias):
    r = subprocess.run([sys.executable, "-c", f"import {Path(alias).stem}"], cwd=SERVER,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "ImportError" in r.stderr and CLI_ALIASES[alias] in r.stderr


def test_textbook_cli_alias_forwards_to_textbook_indexer():
    r = subprocess.run([sys.executable, "textbook_indexer_v3.py", "--help"], cwd=SERVER,
                       capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr
    assert "--corpus" in r.stdout and "--holding-report" in r.stdout
    assert "renamed to textbook_indexer.py" in r.stderr
