"""Only one reranker service per port, however many clients ask for it and
however busy it is. Real subprocesses and sockets on a free port; the model is a
fake, so no torch and no GPU.

Every service started here is stopped through its own GPU-lease directory (a
PAUSE flag in tmp_path), so no test ever signals a process by PID.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SERVER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER_DIR))

import reranker as RR  # noqa: E402
import reranker_service as SVC  # noqa: E402

FAKE_SERVICE = f"""
import os, sys, time
sys.path.insert(0, {str(SERVER_DIR)!r})
import reranker_service as SVC

class Fake:
    name = "fake"

    def __init__(self, model):
        # One file per process: appends from several processes to one file
        # overwrite each other on Windows and would hide a second load.
        open(os.path.join(os.environ["FAKE_MARKS"], f"load-{{os.getpid()}}"), "w").close()
        time.sleep(float(os.environ.get("FAKE_LOAD_S", "0")))

    def score(self, query, docs, max_length=512):
        open(os.path.join(os.environ["FAKE_MARKS"], "scoring"), "w").close()
        time.sleep(float(os.environ.get("FAKE_SCORE_S", "0")))
        return [1.0] * len(docs)

make_handler = SVC.make_handler

def slow_reply_handler(st):
    handler = make_handler(st)
    send = handler._json

    def _json(self, code, obj):
        if "scores" in obj:
            time.sleep(float(os.environ.get("FAKE_REPLY_S", "0")))
        send(self, code, obj)

    handler._json = _json
    return handler

SVC.make_handler = slow_reply_handler
SVC.Scorer = Fake
SVC.main()
"""

CLIENT = """
import subprocess, sys
sys.path.insert(0, sys.argv[1])
import reranker as RR
port, script, lease = int(sys.argv[2]), sys.argv[3], sys.argv[4]
RR.RERANK_PORT = port
RR.RERANK_START_TIMEOUT = 40.0
RR._spawn = lambda: subprocess.Popen(
    [sys.executable, script, "--port", str(port), "--idle", "60", "--lease-state", lease])
print(RR.ensure_running())
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError("condition not reached")


class Services:
    """Starts fake services and takes every one of them down again."""

    def __init__(self, tmp_path: Path):
        self.port = _free_port()
        self.lease = tmp_path / "lease"
        self.lease.mkdir()
        self.marks = tmp_path / "marks"
        self.marks.mkdir()
        self.script = tmp_path / "fake_service.py"
        self.script.write_text(FAKE_SERVICE, encoding="utf-8")
        self.procs: list[subprocess.Popen] = []

    def start(self) -> subprocess.Popen:
        p = subprocess.Popen([sys.executable, str(self.script), "--port", str(self.port),
                              "--idle", "60", "--lease-state", str(self.lease)])
        self.procs.append(p)
        return p

    def loads(self) -> int:
        return len(list(self.marks.glob("load-*")))

    def pause(self):
        (self.lease / "PAUSE").write_text("x")

    def stop_all(self):
        self.pause()
        for p in self.procs:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()  # our own Popen handle
        # Services started by client subprocesses have no handle here: wait for
        # them to see PAUSE and release the port.
        _wait(lambda: not _listening(self.port))


def _listening(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        return True
    except OSError:
        return False


@pytest.fixture
def services(tmp_path, monkeypatch):
    s = Services(tmp_path)
    monkeypatch.setenv("FAKE_MARKS", str(s.marks))
    monkeypatch.setattr(RR, "RERANK_PORT", s.port)
    monkeypatch.setattr(RR, "RERANK_START_TIMEOUT", 30.0)
    monkeypatch.setattr(RR, "_last_start_failure", 0.0)
    yield s
    s.stop_all()


def test_second_service_on_the_same_port_exits_before_loading(services, monkeypatch):
    monkeypatch.setenv("FAKE_LOAD_S", "3")
    first = services.start()
    _wait(lambda: services.loads() == 1)
    second = services.start()
    assert second.wait(timeout=15) == 4
    assert services.loads() == 1
    assert first.poll() is None


def test_client_waits_for_a_loading_service_instead_of_starting_another(services, monkeypatch):
    monkeypatch.setenv("FAKE_LOAD_S", "4")
    monkeypatch.setattr(RR, "HEALTH_TIMEOUT_S", 0.5, raising=False)
    spawned = []

    def spawn():
        spawned.append(1)
        return services.start()

    monkeypatch.setattr(RR, "_spawn", spawn)
    services.start()
    _wait(lambda: services.loads() == 1)
    assert RR.ensure_running() == "warm"
    assert spawned == [] and services.loads() == 1


def test_concurrent_client_processes_end_up_with_one_service(services, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LOAD_S", "5")
    client = tmp_path / "client.py"
    client.write_text(CLIENT, encoding="utf-8")
    args = [sys.executable, str(client), str(SERVER_DIR), str(services.port),
            str(services.script), str(services.lease)]
    # Output to files: the service inherits the handles and outlives the client.
    outs = [tmp_path / f"client{i}.log" for i in range(4)]
    procs = []
    for out in outs:
        with open(out, "w") as f:
            procs.append(subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT))
    codes = [p.wait(timeout=90) for p in procs]
    assert codes == [0, 0, 0, 0], [o.read_text() for o in outs]
    assert services.loads() == 1


def test_client_starts_a_new_service_once_an_exiting_one_lets_go(services, monkeypatch):
    # Stand-in for a service on its way out: holds the port, answers nothing.
    old = socket.socket()
    old.bind(("127.0.0.1", services.port))
    old.listen(5)
    closed = threading.Event()

    def let_go():
        old.close()
        closed.set()

    spawned = []

    def spawn():
        spawned.append(closed.is_set())
        return services.start()

    monkeypatch.setattr(RR, "_spawn", spawn)
    monkeypatch.setattr(RR, "HEALTH_TIMEOUT_S", 0.5, raising=False)
    timer = threading.Timer(5.0, let_go)
    timer.start()
    try:
        assert RR.ensure_running() == "cold"
        assert spawned == [True]  # exactly one, and only after the port was free
    finally:
        timer.cancel()
        old.close()


def test_client_gives_up_on_a_port_that_never_answers(services, monkeypatch):
    other = socket.socket()
    other.bind(("127.0.0.1", services.port))
    other.listen(5)
    spawned = []
    monkeypatch.setattr(RR, "_spawn", lambda: spawned.append(1))
    monkeypatch.setattr(RR, "HEALTH_TIMEOUT_S", 0.2, raising=False)
    monkeypatch.setattr(RR, "RERANK_START_TIMEOUT", 1.5)
    try:
        with pytest.raises(RR.RerankUnavailable, match="held"):
            RR.ensure_running()
        assert spawned == []
    finally:
        other.close()


def test_client_that_loses_the_start_race_waits_for_the_winner(services, monkeypatch):
    monkeypatch.setenv("FAKE_LOAD_S", "6")
    monkeypatch.setattr(RR, "HEALTH_TIMEOUT_S", 0.5)
    spawned = []

    def spawn():
        # Another process gets the port between our check and our child's bind.
        services.start()
        _wait(lambda: services.loads() == 1)
        spawned.append(services.start())
        return spawned[-1]

    monkeypatch.setattr(RR, "_spawn", spawn)
    assert RR.ensure_running() == "cold"
    assert [p.poll() for p in spawned] == [4]
    assert services.loads() == 1


def test_client_starts_again_if_the_port_came_free_after_a_lost_race(services, monkeypatch):
    class Lost:
        def poll(self):
            return 4

    spawned = []

    def spawn():
        # The first child found the port taken; by now the holder has gone.
        spawned.append(Lost() if not spawned else services.start())
        return spawned[-1]

    monkeypatch.setattr(RR, "_spawn", spawn)
    assert RR.ensure_running() == "cold"
    assert len(spawned) == 2 and services.loads() == 1


def test_a_slow_health_reply_still_counts(services):
    # A busy machine can take seconds to answer; the old 1.5 s limit gave up.
    class SlowHealth(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            time.sleep(3)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

    server = ThreadingHTTPServer(("127.0.0.1", services.port), SlowHealth)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        assert RR.ensure_running() == "warm"
    finally:
        server.shutdown()
        server.server_close()


def test_queries_during_the_backoff_are_skipped_quickly(services, monkeypatch):
    monkeypatch.setattr(RR, "_spawn", lambda: pytest.fail("must not start during the backoff"))
    monkeypatch.setattr(RR, "_last_start_failure", time.time())

    def skip_time():
        t = time.time()
        with pytest.raises(RR.RerankUnavailable, match="recently"):
            RR.ensure_running()
        return time.time() - t

    assert skip_time() < 0.5  # free port: nothing to probe
    silent = socket.socket()
    silent.bind(("127.0.0.1", services.port))
    silent.listen(5)
    try:
        assert skip_time() < RR.HEALTH_TIMEOUT_S / 2  # held and silent: short probe only
    finally:
        silent.close()


# --- inside one service -------------------------------------------------------

class Gate:
    """A scorer that stays inside a batch until the test lets it out."""
    name = "fake"

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def score(self, query, docs, max_length=512):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(20)
        return [1.0] * len(docs)


def _rerank(base, results):
    req = urllib.request.Request(base + "/rerank", data=json.dumps({"query": "q", "docs": ["a"]}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            results.append(r.status)
    except urllib.error.HTTPError as e:
        results.append(e.code)


@pytest.fixture
def gated():
    gate = Gate()
    server = SVC.QuietServer(("127.0.0.1", 0), None)
    st = SVC.State(gate, 60.0, None)
    server.RequestHandlerClass = SVC.make_handler(st)
    th = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    yield gate, st, f"http://127.0.0.1:{server.server_address[1]}"
    gate.release.set()
    server.shutdown()
    server.server_close()


def test_health_answers_while_a_batch_is_scoring(gated):
    gate, _, base = gated
    done = []
    client = threading.Thread(target=_rerank, args=(base, done))
    client.start()
    assert gate.entered.wait(5)
    with urllib.request.urlopen(base + "/health", timeout=3) as r:
        assert json.loads(r.read())["ok"] is True
    assert done == []  # the batch really was still running
    gate.release.set()
    client.join(10)
    assert done == [200]


def test_queued_batch_is_refused_once_the_service_is_stopping(gated):
    gate, st, base = gated
    done = []
    first = threading.Thread(target=_rerank, args=(base, done))
    first.start()
    assert gate.entered.wait(5)
    second = threading.Thread(target=_rerank, args=(base, done))
    second.start()
    time.sleep(0.5)  # the second request is now waiting for the GPU
    st.stopping = True
    gate.release.set()
    first.join(10)
    second.join(10)
    assert sorted(done) == [200, 503]
    assert gate.calls == 1


def test_a_claim_only_a_request_saw_still_ends_the_service(tmp_path, monkeypatch):
    # The claim can be gone again before the watcher next looks. The service has
    # already refused work by then, so it must exit and free the port.
    monkeypatch.setattr(SVC, "WATCH_INTERVAL_S", 0.05)
    server = SVC.QuietServer(("127.0.0.1", 0), None)
    st = SVC.State(Gate(), 60.0, tmp_path)
    server.RequestHandlerClass = SVC.make_handler(st)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        (tmp_path / "PAUSE").write_text("x")
        done = []
        _rerank(f"http://127.0.0.1:{server.server_address[1]}", done)
        assert done == [503]
        (tmp_path / "PAUSE").unlink()
        watcher = threading.Thread(target=SVC.watcher, args=(st, server), daemon=True)
        watcher.start()
        watcher.join(5)
        assert not watcher.is_alive()
    finally:
        server.shutdown()
        server.server_close()


def _ready_service(services, monkeypatch):
    proc = services.start()
    _wait(lambda: services.loads() == 1)  # the port is bound before the load
    monkeypatch.setattr(RR, "_spawn", lambda: pytest.fail("service already started"))
    assert RR.ensure_running() == "warm"
    return proc, f"http://127.0.0.1:{services.port}"


def test_service_finishes_the_batch_in_flight_before_exiting(services, monkeypatch):
    monkeypatch.setenv("FAKE_SCORE_S", "5")
    monkeypatch.setenv("FAKE_REPLY_S", "3")  # the reply too, not only the batch
    proc, base = _ready_service(services, monkeypatch)
    done = []
    client = threading.Thread(target=_rerank, args=(base, done))
    client.start()
    _wait(lambda: (services.marks / "scoring").exists())
    services.pause()
    client.join(20)
    assert done == [200]
    assert proc.wait(timeout=15) == 0


def test_a_stalled_connection_does_not_hold_up_the_exit(services, monkeypatch):
    proc, _ = _ready_service(services, monkeypatch)
    stalled = socket.create_connection(("127.0.0.1", services.port))  # sends nothing
    try:
        time.sleep(0.5)  # accepted: a handler thread is now reading from it
        services.pause()
        assert proc.wait(timeout=10) == 0
    finally:
        stalled.close()
