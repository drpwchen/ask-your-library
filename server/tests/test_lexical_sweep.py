"""Lexical sweep: terms, the ripgrep scan, windows, candidates, and how they join broad_search.

ripgrep itself is replaced by a small Python script with the same output format, so the parsing,
the abbreviation rule, the timeout and the cut are tested without the binary; one test runs the
real ripgrep when the machine has it.

Run directly (`python server/tests/test_lexical_sweep.py`) or under pytest.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("VAULT_PATH", tempfile.mkdtemp(prefix="vsearch_test_vault_"))

import broad_search as BS  # noqa: E402
import lexical_sweep as LX  # noqa: E402

try:
    import mcp_server
except ImportError:  # lancedb / ollama not installed
    mcp_server = None


# --------------------------------------------------------------------------- terms

def test_clean_terms_strips_dedups_and_caps():
    out = LX.clean_terms(["- Claw hand", "claw   hand", "1. Griffe", "", None, "x" * 80, "OA", "oa"])
    assert out == ["Claw hand", "Griffe", "OA"]
    assert len(LX.clean_terms([f"term{i}" for i in range(60)])) == LX.MAX_TERMS
    assert LX.clean_terms("single") == ["single"] and LX.clean_terms(None) == []


def test_variants_and_abbreviations():
    assert LX.term_variants("claw hand") == ["claw hand", "claw-hand"]
    assert LX.term_variants("強直 性") == ["強直 性"] and LX.term_variants("OA") == ["OA"]
    assert LX.is_abbreviation("OA") and LX.is_abbreviation("C8") and not LX.is_abbreviation("griffe")
    assert LX.parse_terms_line("a | b; c ||") == ["a", "b", "c"]


def test_rewrite_output_splits_phrasings_from_terms():
    text = "1. first\n- second\nterms: claw hand | griffe\n  Terms：爪形手 | OA\nthird\n"
    ph, terms = BS.split_rewrite_output(text, 8)
    assert ph == ["first", "second", "third"]
    assert LX.clean_terms(terms) == ["claw hand", "griffe", "爪形手", "OA"]
    assert BS.parse_rewrites(text, 8)[2].startswith("terms:")      # the old parser is untouched


# --------------------------------------------------------------------------- the scan

FAKE_RG = r'''
import sys, os, time
a = sys.argv[1:]
if os.environ.get("FAKE_RG_SLEEP"):
    sys.stdout.write("./late.md\0" + "9:Claw Hand\n"); sys.stdout.flush()
    time.sleep(float(os.environ["FAKE_RG_SLEEP"]))
fixed = "-F" in a
pats = [a[i + 1] for i, x in enumerate(a) if x == "-e"]
lines = []
if fixed:
    lines += ["./b/ch1.md\0" + "12:Claw Hand", "./b/ch1.md\0" + "30:claw-hand", "./b/ch1.md\0" + "31:GRIFFE",
              "./b/ch2.md\0" + "5:griffe", "./a\\ch3.md\0" + "2:Claw Hand", "./b/ch3.md\0" + "2:not a term"]
else:
    assert all(p.startswith("\\b") and p.endswith("\\b") for p in pats), pats
    lines += ["./b/ch2.md\0" + "8:OA", "./b/ch1.md\0" + "30:oa"]
sys.stdout.write("\n".join(lines) + "\n")
sys.exit(0)
'''


def _fake_rg():
    p = Path(tempfile.mkdtemp(prefix="vsearch_fakerg_")) / "rg.py"
    p.write_text(FAKE_RG, encoding="utf-8")
    return [sys.executable, str(p)]


def test_scan_parses_terms_per_file_and_runs_abbreviations_apart():
    hits, complete = LX.scan(".", ["claw hand", "griffe", "OA"], _fake_rg())
    assert complete
    assert set(hits) == {"b/ch1.md", "b/ch2.md", "a/ch3.md"}          # ./ and backslashes normalised, junk dropped
    assert hits["b/ch1.md"]["terms"] == {0, 1, 2} and hits["b/ch1.md"]["n"] == 4
    assert hits["b/ch1.md"]["lines"] == [12, 30, 31]
    assert hits["b/ch2.md"]["terms"] == {1, 2} and hits["a/ch3.md"]["terms"] == {0}
    assert LX.best_units(hits) == ["b/ch1.md", "b/ch2.md", "a/ch3.md"]    # most distinct terms first
    assert LX.best_units(hits, 2) == ["b/ch1.md", "b/ch2.md"]


def test_scan_timeout_keeps_what_was_found_and_says_incomplete():
    os.environ["FAKE_RG_SLEEP"] = "20"
    try:
        hits, complete = LX.scan(".", ["claw hand"], _fake_rg(), timeout=2)
    finally:
        del os.environ["FAKE_RG_SLEEP"]
    assert complete is False and hits["late.md"]["terms"] == {0}


def test_scan_error_raises():
    p = Path(tempfile.mkdtemp()) / "bad.py"
    p.write_text("import sys\nsys.stderr.write('regex parse error')\nsys.exit(2)\n", encoding="utf-8")
    try:
        LX.scan(".", ["x"], [sys.executable, str(p)])
    except RuntimeError as e:
        assert "exited 2" in str(e) and "regex parse error" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def test_cut_keeps_the_best_files_over_all_corpora():
    h = {"textbook": {"a.md": {"terms": {0, 1, 2}, "n": 3}, "b.md": {"terms": {0}, "n": 9}},
         "vault": {"n.md": {"terms": {0, 1}, "n": 1}}}
    kept = LX.cut(h, 2)
    assert set(kept["textbook"]) == {"a.md"} and set(kept["vault"]) == {"n.md"}
    assert LX.cut(h, 10)["textbook"].keys() == {"a.md", "b.md"}


def test_real_ripgrep_agrees_with_the_fake_format():
    rg = LX.find_rg()
    if rg is None:
        return                                          # no ripgrep here: nothing to compare against
    root = Path(tempfile.mkdtemp(prefix="vsearch_lex_"))
    (root / "b").mkdir()
    (root / "b" / "ch1.md").write_text("intro\nthe Claw  Hand sign\nand a COAT\nOA of the knee\n", encoding="utf-8")
    (root / "b" / "ch2.md").write_text("claw-hand again\nclaw hand twice\n", encoding="utf-8")
    (root / "b" / "skip.txt").write_text("claw hand\n", encoding="utf-8")
    hits, complete = LX.scan(root, ["claw hand", "OA", "griffe"], rg)
    assert complete and set(hits) == {"b/ch1.md", "b/ch2.md"}
    assert hits["b/ch2.md"]["terms"] == {0} and hits["b/ch2.md"]["lines"] == [1, 2]
    assert hits["b/ch1.md"]["terms"] == {1} and hits["b/ch1.md"]["lines"] == [4]    # "COAT" is not "OA"
    # "Claw  Hand" has two spaces: not the term "claw hand" (a limit of fixed-string search)


# --------------------------------------------------------------------------- windows and candidates

DOC = ["# Title", "", "## Section A", "text a1", "text a2", "### Sub", "x"] + [f"filler {i}" for i in range(40)] \
    + ["## Section B", "the claw hand sign", "after 1", "after 2"]


def test_windows_cut_around_the_hits_and_merge_neighbours():
    w = LX.windows(DOC, [4, 5])                                  # two hits one line apart: one window
    assert len(w) == 1 and w[0]["hit"] == "text a1" and w[0]["top"] == "Section A" and w[0]["heading"] == "Section A"
    assert w[0]["text"].startswith("# Title") and "text a2" in w[0]["text"]
    far = LX.windows(DOC, [4, 49])                               # two far hits: two windows
    assert [x["top"] for x in far] == ["Section A", "Section B"] and far[1]["hit"] == "the claw hand sign"
    assert far[1]["text"].endswith("after 2") and "filler 5" not in far[1]["text"]
    assert LX.windows(DOC, [4, 20, 49, 50])[:2] == LX.windows(DOC, [4, 20, 49, 50])[:2] and len(LX.windows(DOC, [4, 20, 49])) == 2
    assert LX.windows(DOC, []) == []


def test_candidates_carry_unit_terms_and_the_hit(tmp=None):
    root = Path(tempfile.mkdtemp(prefix="vsearch_lexroot_"))
    (root / "b").mkdir()
    (root / "b" / "ch1.md").write_text("\n".join(DOC), encoding="utf-8")
    (root / "n.md").write_text("\n".join(DOC), encoding="utf-8")
    hits = {"b/ch1.md": {"terms": {0, 2}, "n": 2, "lines": [4, 49]}, "n.md": {"terms": {1}, "n": 1, "lines": [49]},
            "gone.md": {"terms": {0}, "n": 1, "lines": [1]}, "nope.md": {"terms": {0}, "n": 1, "lines": [1]}}
    info = {"b/ch1.md": {"title": "Book", "raw": {"meta": {"year": 2020}}}, "n.md": {"title": "Note", "folder": "52"},
            "gone.md": {"title": "x"}}
    terms = ["claw hand", "griffe", "OA"]
    tb = LX.candidates("textbook", root, terms, {k: hits[k] for k in ("b/ch1.md", "gone.md", "nope.md")}, info.get)
    assert [c["section"] for c in tb] == ["Section A", "Section B"]       # gone.md: not on disk; nope.md: refused
    assert all(c["unit"] == ("textbook", "b/ch1.md") and c["n_terms"] == 2 and c["n_hits"] == 0 for c in tb)
    assert tb[0]["matched"] == ["claw hand", "OA"] and tb[1]["hit"] == "the claw hand sign" and tb[0]["raw"]["meta"]["year"] == 2020
    assert len({c["key"] for c in tb}) == 2 and tb[0]["lex"] is True
    vt = LX.candidates("vault", root, terms, {"n.md": hits["n.md"]}, info.get)
    assert vt[0]["unit"] == ("vault", "n.md", "Section B") and vt[0]["folder"] == "52" and vt[0]["title"] == "Note"
    assert vt[0]["unit"] == BS.vault_unit("n.md", "Section B > Sub")        # same unit as a semantic hit in that section


def test_lexical_candidates_join_the_pool_merge_into_units_and_render():
    sem = {"corpus": "textbook", "key": ("textbook", "p1"), "unit": ("textbook", "b/ch1.md"), "file": "b/ch1.md",
           "title": "Book", "section": "Sec", "pages": "p.3", "text": "semantic passage", "hit": "", "raw": {}}
    lex = {"corpus": "textbook", "key": ("textbook", "b/ch1.md", "H", "lex"), "unit": ("textbook", "b/ch1.md"),
           "file": "b/ch1.md", "title": "Book", "section": "H", "pages": "", "text": "line\nthe claw hand sign\nline",
           "hit": "the claw hand sign", "rrf": 0.0, "hits": {}, "n_hits": 0, "lex": True, "n_terms": 3,
           "matched": ["claw hand", "griffe", "OA"], "raw": {}}
    only = dict(lex, key=("textbook", "z.md", "H", "lex"), unit=("textbook", "z.md"), file="z.md", n_terms=1,
                matched=["griffe"])
    scores = {"semantic passage": 0.2, "line": 0.9}

    def scorer(q, docs):
        return [scores["semantic passage" if "semantic" in d else "line"] for d in docs]

    out = BS.collect("q", ["q"], {"textbook": lambda q: [sem]}, scorer=scorer, extras=lambda: ([lex, only], ["note x"]))
    assert out["n_candidates"] == 3 and out["n_units"] == 2 and out["n_lexical"] == 2
    top = out["results"][0]
    assert top["file"] == "b/ch1.md" and top["section"] == "H" and top["n_hits"] == 1 and top["n_terms"] == 3
    assert top["also"] == ["Sec p.3"] and "note x" in out["notes"]
    text = BS.render("q", ["q"], out, excerpt_chars=100)
    assert "· 3 terms" in text and "matched: claw hand, griffe, OA" in text and "the claw hand sign" in text
    # a failing sweep never fails the search
    out = BS.collect("q", ["q"], {"textbook": lambda q: [sem]}, extras=lambda: 1 / 0)
    assert out["results"] and any("lexical sweep failed" in n for n in out["notes"])
    # the sweep runs in the serial path too
    out = BS.collect("q", ["q"], {"textbook": lambda q: [sem]}, extras=lambda: ([only], []), parallel=False)
    assert out["n_lexical"] == 1


# --------------------------------------------------------------------------- the MCP wiring

if mcp_server is not None:
    import contextlib

    @contextlib.contextmanager
    def _wired(tmp_root, accepts, rewrite_cmd="", rg=None):
        calls = {"textbook": [], "scan": []}

        def tb_raw(arguments, ctx=None, corpus="textbook"):
            calls["textbook"].append(arguments["query"])
            return [{"parent_id": "p1", "file": "b/ch1.md", "book": "Book", "section": "S", "section_path": "S",
                     "parent_text": "semantic passage about it", "text": "semantic", "page_start": 1, "page_end": 1,
                     "meta": {}}]

        def score(q, docs, max_length=512):
            return [1.0 if "claw" in d.lower() else 0.1 for d in docs], {}

        names = {"_textbook_search_v2_raw": tb_raw, "lecture_enabled": lambda: False, "VAULT_PATH": None,
                 "BROAD_REWRITE_CMD": rewrite_cmd, "TEXTBOOK_RERANK": True,
                 "textbook_corpus_root": lambda db_path=None: str(tmp_root),
                 "_lexical_accepts": lambda corpus, ct, scope: accepts}
        saved = {n: getattr(mcp_server, n) for n in names}
        saved_rr = (mcp_server.RR.enabled, mcp_server.RR.score, mcp_server.LX.find_rg)
        for n, v in names.items():
            setattr(mcp_server, n, v)
        mcp_server.RR.enabled = lambda: True
        mcp_server.RR.score = score
        mcp_server.LX.find_rg = lambda: rg
        try:
            yield calls
        finally:
            for n, v in saved.items():
                setattr(mcp_server, n, v)
            mcp_server.RR.enabled, mcp_server.RR.score, mcp_server.LX.find_rg = saved_rr

    def _root():
        root = Path(tempfile.mkdtemp(prefix="vsearch_lexwire_"))
        (root / "b").mkdir()
        (root / "b" / "ch1.md").write_text("# H\nintro\nthe Claw Hand sign here\nend\n", encoding="utf-8")
        (root / "b" / "ch2.md").write_text("# G\nclaw hand in another chapter\n", encoding="utf-8")
        (root / "b" / "old.md").write_text("claw hand in a superseded edition\n", encoding="utf-8")
        return root

    def test_terms_argument_runs_the_sweep_and_respects_what_the_index_may_show():
        root = _root()
        fake = Path(tempfile.mkdtemp()) / "rg.py"
        fake.write_text("import sys\nprint('./b/ch1.md\\0003:Claw Hand')\nprint('./b/ch2.md\\0002:claw hand')\n"
                        "print('./b/old.md\\0001:claw hand')\nprint('./b/ch1.md\\0003:claw hand')\n", encoding="utf-8")
        accepts = {"b/ch1.md": {"title": "Book", "raw": {"meta": {}}}, "b/ch2.md": {"title": "Book", "raw": {"meta": {}}}}
        with _wired(root, accepts, rg=[sys.executable, str(fake)]) as calls:
            text = mcp_server.handle_tool_call("broad_search", {"question": "Q", "terms": ["claw hand"]})
        assert "b/ch2.md" in text and "b/old.md" not in text                 # not in the index: never shown
        assert "matched: claw hand" in text and "the Claw Hand sign here" in text, text
        assert "lexical sweep: 1 terms matched 2 files, 2 kept (2 textbook)" in text
        assert text.count("(b/ch1.md)") == 1                                  # semantic + lexical: one unit
        with _wired(root, accepts, rg=[sys.executable, str(fake)]):
            plain = mcp_server.handle_tool_call("broad_search", {"question": "Q"})
            off = mcp_server.handle_tool_call("broad_search", {"question": "Q", "terms": ["claw hand"], "lexical": False})
        assert "lexical sweep" not in plain and "lexical sweep" not in off and "b/ch2.md" not in off

    def test_no_ripgrep_is_a_note_not_an_error():
        with _wired(_root(), {}, rg=None):
            text = mcp_server.handle_tool_call("broad_search", {"question": "Q", "terms": ["claw hand"]})
        assert "lexical sweep skipped: ripgrep not found" in text and "[textbook]" in text

    def test_rewrite_command_terms_feed_the_sweep():
        cmd = _script_cmd("import sys\nsys.stdin.read()\nprint('alpha')\nprint('terms: claw hand | griffe')\n")
        seen = []
        with _wired(_root(), {}, rewrite_cmd=cmd, rg=[sys.executable, "-c", "pass"]) as calls:
            orig = mcp_server._lexical_extras
            mcp_server._lexical_extras = lambda terms, wanted, ct, scope: seen.append(terms) or (lambda: ([], []))
            try:
                mcp_server.handle_tool_call("broad_search", {"question": "Q0", "terms": ["own term"]})
            finally:
                mcp_server._lexical_extras = orig
        assert calls["textbook"] == ["Q0", "alpha"] and seen == [["own term", "claw hand", "griffe"]]

    def _script_cmd(body):
        p = Path(tempfile.mkdtemp(prefix="vsearch_rw_")) / "rw.py"
        p.write_text(body, encoding="utf-8")
        return f'"{sys.executable}" "{p}"'

    def test_tool_schema_lists_terms():
        t = next(t for t in mcp_server.TOOLS if t["name"] == "broad_search")
        assert t["inputSchema"]["properties"]["terms"]["type"] == "array"


if __name__ == "__main__":
    import traceback

    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception:  # noqa: BLE001
                failed += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if failed else 0)
