"""Running the test suite must not delete the textbook index the config points at.

A developer's checkout usually has VAULT_SEARCH_TEXTBOOK_DB_PATH set to the real
index (a full rebuild takes hours). This runs test_v3_search.py in a child
process with that variable aimed at a stand-in index in a temp dir, and checks
the stand-in is still there afterwards.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("lancedb")

HERE = Path(__file__).resolve().parent


def test_v3_search_tests_leave_the_configured_index_alone(tmp_path):
    live = tmp_path / "live_textbook_db"
    live.mkdir()
    marker = live / "textbook_chunks.lance" / "keep.txt"
    marker.parent.mkdir()
    marker.write_text("real index", encoding="utf-8")
    env = dict(os.environ, VAULT_SEARCH_TEXTBOOK_DB_PATH=str(live))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        str(HERE / "test_v3_search.py")],
                       cwd=str(HERE.parent), env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert marker.exists(), "test_v3_search.py deleted the configured textbook index"
