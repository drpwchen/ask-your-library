"""Deprecated command name: renamed to textbook_indexer.py.

Kept only so scripts that still run `python textbook_indexer_v3.py ...` keep
working; it forwards every argument to textbook_indexer.main(). Not a module:
importing it raises ImportError (import textbook_indexer instead). Will be
removed in a later release.
"""
import sys

if __name__ != "__main__":
    raise ImportError("textbook_indexer_v3 was renamed to textbook_indexer; import that instead")

print("[deprecated] textbook_indexer_v3.py was renamed to textbook_indexer.py; "
      "update the command (this alias will be removed)", file=sys.stderr, flush=True)
import textbook_indexer  # noqa: E402

sys.exit(textbook_indexer.main())
