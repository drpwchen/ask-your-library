"""/api/reindex with the parent-child index on.

The route hands the note to `vault_indexer.py` in another process. Two things
went wrong silently: a server pointed at a v3-profile database got a child that
refused to run (no --profile/--db), and the child's output was thrown away, so
the answer stayed "queued" while search kept serving the old text.
"""

import json
import logging
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("lancedb")
pytest.importorskip("fastapi")

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))

import api_server  # noqa: E402


class _Proc:
    def __init__(self, rc):
        self.rc = rc

    def wait(self):
        return self.rc


@pytest.fixture
def route(tmp_path, monkeypatch):
    """The route with the v2 flag on and the child process stubbed out."""
    vault, db, data = tmp_path / "vault", tmp_path / "db", tmp_path / "data"
    for d in (vault, db, data):
        d.mkdir()
    (vault / "Note.md").write_text("some text", encoding="utf-8")
    monkeypatch.setattr(api_server, "VAULT_PATH", vault)
    monkeypatch.setattr(api_server, "DB_PATH", db, raising=False)
    monkeypatch.setattr(api_server, "DATA_DIR", data, raising=False)
    monkeypatch.setattr(api_server, "vault_v2_active", lambda: True)
    child = {"rc": 0, "output": "", "calls": [], "raise": None}

    def popen(cmd, **kwargs):
        if child["raise"]:
            raise child["raise"]
        child["calls"].append(cmd)
        out = kwargs.get("stdout")
        if hasattr(out, "write"):
            out.write(child["output"].encode("utf-8"))
        return _Proc(child["rc"])

    monkeypatch.setattr(api_server.subprocess, "Popen", popen)

    def call():
        res = api_server.reindex_note(api_server.ReindexRequest(file="Note.md"))
        for t in threading.enumerate():
            if t.name == "reindex-watch":
                t.join(10)
        return res

    return call, child, db, data


def test_v2_database_keeps_the_plain_incremental_command(route):
    call, child, _, _ = route
    call()
    assert child["calls"][0][2:] == ["--incremental"]


def test_v3_database_is_written_with_its_profile_and_path(route):
    call, child, db, _ = route
    (db / "_vault_state").mkdir()
    call()
    assert child["calls"][0][2:] == ["--incremental", "--profile", "v3", "--db", str(db)]


def test_answer_does_not_claim_the_note_is_searchable(route):
    call, _, _, _ = route
    res = call()
    assert res["status"] == "queued"
    assert "visible" not in res["detail"]
    assert "not finished" in res["detail"]


def test_failed_indexer_is_logged_with_its_output(route, caplog):
    call, child, _, data = route
    child["rc"], child["output"] = 1, "[refuse] wrong profile\n"
    with caplog.at_level(logging.ERROR, logger="vault-search"):
        call()
    assert "exited with code 1" in caplog.text
    assert "[refuse] wrong profile" in caplog.text
    (log,) = (data / "reindex_logs").glob("*.log")
    kept = log.read_text(encoding="utf-8")
    assert "[refuse] wrong profile" in kept and "exited with code 1" in kept


def test_dropped_chunks_are_warned_about_although_the_exit_code_is_zero(route, caplog):
    call, child, _, _ = route
    child["output"] = "  Embed failures: 2\n  dropped chunks, re-run\n"
    with caplog.at_level(logging.WARNING, logger="vault-search"):
        call()
    assert "dropped chunks" in caplog.text


def test_indexer_that_cannot_start_is_not_reported_as_queued(route):
    call, child, _, _ = route
    child["raise"] = OSError("no interpreter")
    res = call()
    assert res.status_code == 500
    assert "no interpreter" in json.loads(res.body)["error"]


def test_old_logs_are_pruned(route):
    call, _, _, data = route
    logs = data / "reindex_logs"
    logs.mkdir()
    for i in range(30):
        (logs / f"20000101-000000-{i:09d}.log").write_text("old", encoding="utf-8")
    call()
    assert len(list(logs.glob("*.log"))) == api_server.REINDEX_LOGS_KEPT


# --- end to end: real child process, temp vault and database, fake embedder ---

class _FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        inp = req.get("input") or []
        inp = [inp] if isinstance(inp, str) else inp
        body = json.dumps({"model": req.get("model"),
                           "embeddings": [[1.0] + [0.0] * 1023 for _ in inp]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


# Runs in its own interpreter: config.py fixes every path at import time.
_REQUEST = """
import sys, threading
sys.path.insert(0, sys.argv[1])
import api_server
res = api_server.reindex_note(api_server.ReindexRequest(file="Ref/Note.md"))
assert res["status"] == "queued", res
for t in threading.enumerate():
    if t.name == "reindex-watch":
        t.join(240)
"""


@pytest.mark.parametrize("profile", ["v2", "v3"])
def test_reindexed_note_reaches_the_database_search_reads(tmp_path, profile):
    import lancedb

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    vault, data = tmp_path / "vault", tmp_path / "data"
    (vault / "Ref").mkdir(parents=True)
    data.mkdir()
    note = vault / "Ref" / "Note.md"
    body = "alpha beta gamma delta " * 20
    note.write_text(f"# Title\n\nOLDMARKER {body}", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VAULT_", "OLLAMA_"))}
    env.update(VAULT_PATH=str(vault), VAULT_SEARCH_DATA_DIR=str(data),
               OLLAMA_HOST=f"http://127.0.0.1:{srv.server_port}")
    db = data / f"lance_db_{profile}"
    build = [sys.executable, str(SERVER / "vault_indexer.py")]
    if profile == "v3":
        build += ["--profile", "v3", "--db", str(db)]
    else:
        env["VAULT_SEARCH_DB_PATH"] = str(db)

    def run(cmd):
        r = subprocess.run(cmd, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=300)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]

    try:
        run(build)
        # As the README switches over: the server now points at that database.
        env["VAULT_SEARCH_DB_PATH"] = str(db)
        (data / "vault_v2.enabled").write_text("", encoding="utf-8")
        note.write_text(f"# Title\n\nNEWMARKER {body}", encoding="utf-8")
        run([sys.executable, "-c", _REQUEST, str(SERVER)])
    finally:
        srv.shutdown()
        srv.server_close()

    table = lancedb.connect(str(db)).open_table("vault_chunks_v2")
    text = " ".join(table.search().select(["text"]).limit(100).to_pandas()["text"])
    logs = "".join(p.read_text(encoding="utf-8") for p in (data / "reindex_logs").glob("*.log"))
    assert "NEWMARKER" in text and "OLDMARKER" not in text, logs
