"""Guards that keep a broken measurement from looking like a result.

- harness records whether result text was cut, and e2e refuses a cut run
  (answers written from half a passage are not comparable with full ones);
- the MCP adapter counts a plain-text error reply and a missing tool as errors
  instead of "searched, 0 results".

Stdlib-only, no model calls, temp dirs only.
Run: python eval/tests/test_measurement_guards.py   (or pytest)
"""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import adapters as A  # noqa: E402
import e2e  # noqa: E402
import harness  # noqa: E402

LONG = "x" * 4000


class _FakeSystem:
    def search(self, query, corpora=(), extra=None):
        return {"results": [{"corpus": "textbook", "rank": 1, "book": "B", "file": "B/c.md",
                             "text": LONG}],
                "searched": ["textbook"], "latency_ms": {}, "error": None}


def _harness_run(tmp: Path, *extra: str) -> dict:
    (tmp / "set.jsonl").write_text(json.dumps({"id": "Q1", "query": "q", "corpus": "textbook"}),
                                   encoding="utf-8")
    orig = A.make_system
    A.make_system = lambda *a, **k: _FakeSystem()
    try:
        harness.main(["run", "--set", str(tmp / "set.jsonl"), "--system", "ripgrep",
                      "--out", str(tmp / "run.json"), *extra])
    finally:
        A.make_system = orig
    return json.loads((tmp / "run.json").read_text(encoding="utf-8"))


def test_harness_records_cut_text_in_header():
    with tempfile.TemporaryDirectory() as d:
        run = _harness_run(Path(d))
        assert run["keep_text"] is False
        assert run["text_limit"] == harness.TEXT_LIMIT == 1500
        assert len(run["answers"]["Q1"]["results"][0]["text"]) == 1500


def test_harness_records_kept_text_in_header():
    with tempfile.TemporaryDirectory() as d:
        run = _harness_run(Path(d), "--keep-text")
        assert run["keep_text"] is True and run["text_limit"] is None
        assert len(run["answers"]["Q1"]["results"][0]["text"]) == 4000


def _e2e_args(tmp: Path, run: dict) -> list[str]:
    (tmp / "set.jsonl").write_text(json.dumps({"id": "Q1", "type": "T1", "corpus": "textbook"}),
                                   encoding="utf-8")
    (tmp / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return ["--set", str(tmp / "set.jsonl"), "--run", str(tmp / "run.json"),
            "--out", str(tmp / "out.json"), "--workers", "1", "--model", "m"]


def _e2e_refuses(run: dict) -> str | None:
    """The refusal message, or None if e2e went on to answer (nothing is sent:
    run_one is replaced)."""
    orig = e2e.run_one
    calls = []
    e2e.run_one = lambda q, ans, k, model: calls.append(q["id"]) or {
        "qid": q["id"], "type": "T1", "reply": "r", "grade": {"claims": []}}
    try:
        with tempfile.TemporaryDirectory() as d:
            try:
                e2e.main(_e2e_args(Path(d), run))
            except SystemExit as e:
                assert not calls
                return str(e.code)
            assert calls == ["Q1"]
            return None
    finally:
        e2e.run_one = orig


def _rows(texts):
    return [{"corpus": "textbook", "rank": i, "text": t} for i, t in enumerate(texts, 1)]


def test_e2e_refuses_run_whose_header_says_cut():
    msg = _e2e_refuses({"keep_text": False, "text_limit": 1500,
                        "answers": {"Q1": {"results": _rows(["short"])}}})
    assert msg and "--keep-text" in msg and "harness.py run" in msg


def test_e2e_refuses_headerless_run_that_looks_cut():
    # An old run file has no header; most of its passages stopping at exactly
    # 1500 characters is the mark of the cut (v3.4.0's run: 1136 of 1701 rows).
    texts = ["y" * 1500] * 6 + ["short"] * 4
    msg = _e2e_refuses({"answers": {"Q1": {"results": _rows(texts)}}})
    assert msg and "--keep-text" in msg


def test_e2e_accepts_kept_text_and_uncut_old_runs():
    assert _e2e_refuses({"keep_text": True, "text_limit": None,
                         "answers": {"Q1": {"results": _rows(["y" * 1500] * 5)}}}) is None
    # headerless, one passage happens to be 1500 long: not a cut run
    texts = ["y" * 1500] + ["z" * n for n in (300, 2900, 4100, 800, 1200, 3500, 90, 2000, 1700)]
    assert _e2e_refuses({"answers": {"Q1": {"results": _rows(texts)}}}) is None
    assert _e2e_refuses({"answers": {"Q1": {"results": []}}}) is None


# --- adapters: failures must be counted -----------------------------------------

TB_OK = ('# textbook_search: "q" — 1 passages\n\n'
         "1. **Book_1e** · Ch 1 · p.3-4 · sim 0.71\n   (Book_1e/ch01.md)\nbody text\n")


class _Mcp(A.McpSystem):
    def __init__(self, replies: dict, tools=None):
        self.n = 10
        self.base_url = None
        self.replies = replies
        self.tools = set(tools if tools is not None else replies)

    def call(self, name, args):
        return self.replies[name]


def test_plain_text_vault_error_is_an_error():
    s = _Mcp({"vault_search": "No vault index found. Build one with `python server/indexer.py` (v1) "
                              "or `python server/vault_indexer_v2.py` (v2).",
              "textbook_search": TB_OK})
    r = s.search("q", corpora=("vault", "textbook"))
    assert r["error"] and "vault_search" in r["error"]
    assert r["searched"] == ["textbook"]


def test_missing_tool_is_an_error():
    s = _Mcp({"textbook_search": TB_OK})  # lecture_search not registered
    r = s.search("q", corpora=("textbook", "lecture"))
    assert r["error"] and "lecture_search" in r["error"]
    assert r["searched"] == ["textbook"]


def test_json_error_still_an_error_and_empty_answer_is_not():
    s = _Mcp({"textbook_search": '{"error": "boom"}',
              "vault_search": 'No vault notes found for "q".',
              "lecture_search": 'No lecture passages found for "q".'})
    r = s.search("q", corpora=("vault", "textbook", "lecture"))
    assert r["error"] and "textbook_search" in r["error"]
    assert "vault_search" not in r["error"] and "lecture_search" not in r["error"]
    assert r["searched"] == ["vault", "lecture"] and r["results"] == []


def test_ok_reply_is_not_an_error():
    s = _Mcp({"textbook_search": TB_OK})
    r = s.search("q", corpora=("textbook",))
    assert r["error"] is None and r["searched"] == ["textbook"] and len(r["results"]) == 1


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
