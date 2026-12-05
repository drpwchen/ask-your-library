"""Deprecated command name: renamed to vault_indexer.py.

Kept only so scheduled jobs that still run `python vault_indexer_v2.py ...`
keep working; it forwards every argument to vault_indexer.main(). Not a module:
importing it raises ImportError (import vault_indexer instead). Will be removed
in a later release.
"""
import sys

if __name__ != "__main__":
    raise ImportError("vault_indexer_v2 was renamed to vault_indexer; import that instead")

print("[deprecated] vault_indexer_v2.py was renamed to vault_indexer.py; "
      "update the command (this alias will be removed)", file=sys.stderr, flush=True)
import vault_indexer  # noqa: E402

vault_indexer.main()
