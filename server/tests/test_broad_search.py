"""broad_search: phrasings, rank fusion, reranking, rendering, and the MCP wiring.

The logic (broad_search.py) takes its searches and its scorer as arguments, so most of
this runs with fakes: no index, no GPU, no network. The last tests drive the real tool
entry point (`handle_tool_call`) with the raw searches stubbed.

Run directly (`python server/tests/test_broad_search.py`) or under pytest.
"""

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("VAULT_PATH", tempfile.mkdtemp(prefix="vsearch_test_vault_"))

import broad_search as BS  # noqa: E402

try:
    import mcp_server
except ImportError:  # lancedb / ollama not installed: the pure-logic tests still run
    mcp_server = None


def _c(corpus, key, text="", **kw):
    return {"corpus": corpus, "key": (corpus, key), "file": f"{key}.md", "title": key,
            "section": kw.pop("section", ""), "pages": "", "text": text, "raw": {}, **kw}


# --------------------------------------------------------------------------- phrasings

def test_clean_queries_keeps_question_first_and_drops_duplicates():
    out = BS.clean_queries("  What is X? ", ["what is x?", "  ", "Y  z", "y z", None, 5, "w"])
    assert out == ["What is X?", "Y z", "w"]


def test_clean_queries_caps_phrasings_and_length():
    out = BS.clean_queries("q", [f"p{i}" for i in range(30)] + ["a" * 900])
    assert len(out) == 1 + BS.MAX_QUERIES
    assert BS.clean_queries("q", ["a" * 900])[1] == "a" * BS.MAX_QUERY_CHARS
    assert BS.clean_queries("q", "single") == ["q", "single"]


def test_parse_rewrites_strips_bullets_and_numbering():
    text = "1. first\n- second\n\n  * third\n4) fourth\nfifth"
    assert BS.parse_rewrites(text, 4) == ["first", "second", "third", "fourth"]


def _script(body: str) -> str:
    p = Path(tempfile.mkdtemp(prefix="vsearch_rw_")) / "rw.py"
    p.write_text(body, encoding="utf-8")
    return f'"{sys.executable}" "{p}"'


def test_rewrite_command_gets_question_and_count():
    cmd = _script("import os, sys\nq = sys.stdin.buffer.read().decode('utf-8')\n"
                  "n = int(os.environ['VAULT_SEARCH_REWRITE_N'])\n"
                  "print('\\n'.join(f'{i}. {q} v{i}' for i in range(n + 3)))\n")
    out, note = BS.rewrite_queries("睡不好 insomnia", 4, cmd, timeout=30)
    assert note is None
    assert out == [f"睡不好 insomnia v{i}" for i in range(4)]


def test_rewrite_failures_are_soft():
    assert BS.rewrite_queries("q", 4, "", 5)[0] == []
    out, note = BS.rewrite_queries("q", 4, _script("import sys\nsys.exit(3)\n"), 30)
    assert out == [] and "exited 3" in note
    out, note = BS.rewrite_queries("q", 4, _script("print()\n"), 30)
    assert out == [] and "no phrasings" in note
    out, note = BS.rewrite_queries("q", 4, "definitely-not-a-program-xyz", 5)
    assert out == [] and "failed to start" in note
    out, note = BS.rewrite_queries("q", 4, _script("import time\ntime.sleep(20)\n"), 1)
    assert out == [] and "timed out" in note


# --------------------------------------------------------------------------- fusion

def test_fuse_prefers_what_several_phrasings_find():
    a, b, c = _c("t", "a"), _c("t", "b"), _c("t", "c")
    runs = [[a, b], [c, b], [c]]
    fused = BS.fuse(runs)
    assert [x["key"][1] for x in fused] == ["c", "b", "a"]   # c: #1 #1; b: #2 #2; a: #1 only
    by = {x["key"][1]: x for x in fused}
    assert by["c"]["n_hits"] == 2 and by["c"]["hits"] == {1: 1, 2: 1}
    assert by["a"]["n_hits"] == 1 and by["b"]["hits"] == {0: 2, 1: 2}
    assert abs(by["c"]["rrf"] - 2 / (BS.RRF_K + 1)) < 1e-5


def test_fuse_counts_a_candidate_once_per_phrasing_and_keeps_input_untouched():
    a = _c("t", "a")
    fused = BS.fuse([[a, dict(a), _c("t", "b")]])
    assert [x["key"][1] for x in fused] == ["a", "b"]
    assert fused[0]["n_hits"] == 1 and fused[0]["rrf"] == round(1 / (BS.RRF_K + 1), 6)
    assert "rrf" not in a


def test_fuse_ties_keep_first_appearance():
    fused = BS.fuse([[_c("t", "x"), _c("t", "y")], [_c("t", "y"), _c("t", "x")]])
    assert [x["key"][1] for x in fused] == ["x", "y"]


# --------------------------------------------------------------------------- collect

def _searchers():
    tb = {"q": [_c("textbook", "tb1"), _c("textbook", "tb2")], "p": [_c("textbook", "tb2")]}
    lc = {"q": [_c("lecture", "lc1")], "p": []}
    vt = {"q": [_c("vault", "v1", "vault text")], "p": [_c("vault", "v2")]}
    mk = lambda d: (lambda q: d[q])  # noqa: E731
    return {"textbook": mk(tb), "lecture": mk(lc), "vault": mk(vt)}


def test_collect_without_scorer_orders_by_fusion():
    out = BS.collect("q", ["q", "p"], _searchers(), n_results=10)
    assert out["reranked"] is False
    assert [r["key"][1] for r in out["results"]][0] == "tb2"       # found by both phrasings
    assert {r["corpus"] for r in out["results"]} == {"textbook", "lecture", "vault"}
    assert out["n_candidates"] == 5
    assert out["per_corpus"]["textbook"]["candidates"] == 2


def test_collect_scorer_reorders_against_the_question_and_prior_applies():
    seen = {}

    def scorer(question, docs):
        seen["question"], seen["docs"] = question, docs
        return [{"tb1": 0.1, "tb2": 0.2, "lc1": 5.0, "v1": 0.3, "v2": 0.4}[d.split("\n")[0].split(" · ")[0]]
                for d in docs]

    out = BS.collect("the question", ["q", "p"], _searchers(), n_results=3, scorer=scorer,
                     prior=lambda c: 10.0 if c["key"][1] == "tb1" else 0.0)
    assert seen["question"] == "the question" and len(seen["docs"]) == 5
    assert out["reranked"] is True
    assert [r["key"][1] for r in out["results"]] == ["tb1", "lc1", "v2"]      # tb1 wins on the prior
    assert [r["key"][1] for r in out["rrf_order"]][0] == "tb2"               # fusion order kept for analysis
    assert out["results"][1]["rerank"] == 5.0


def test_collect_scorer_failure_falls_back_with_a_note():
    def boom(q, docs):
        raise RuntimeError("gpu claimed")

    out = BS.collect("q", ["q", "p"], _searchers(), n_results=10, scorer=boom)
    assert out["reranked"] is False and out["results"][0]["key"][1] == "tb2"
    assert any("not reranked" in n and "gpu claimed" in n for n in out["notes"])

    out = BS.collect("q", ["q", "p"], _searchers(), n_results=10, scorer=lambda q, d: [1.0])
    assert out["reranked"] is False and any("not reranked" in n for n in out["notes"])


def test_collect_skips_unavailable_corpus_and_survives_a_failing_search():
    s = _searchers()

    def gone(q):
        raise BS.CorpusUnavailable("no index")

    def flaky(q):
        if q == "p":
            raise OSError("ollama down")
        return [_c("vault", "v1")]

    out = BS.collect("q", ["q", "p"], {**s, "lecture": gone, "vault": flaky}, n_results=10)
    assert "lecture" not in out["per_corpus"]
    assert out["per_corpus"]["vault"]["failures"] == 1
    assert any("lecture: not searched (no index)" in n for n in out["notes"])
    assert any("vault: a search failed" in n for n in out["notes"])
    assert {r["corpus"] for r in out["results"]} == {"textbook", "vault"}


def test_collect_pool_and_result_limits():
    many = [_c("textbook", f"t{i}") for i in range(150)]
    out = BS.collect("q", ["q"], {"textbook": lambda q: many}, n_results=5)
    assert len(out["results"]) == 5 and out["n_candidates"] == 30           # pool floor
    out = BS.collect("q", ["q"], {"textbook": lambda q: many}, n_results=70)
    assert len(out["results"]) == 70 and out["n_candidates"] == BS.POOL_PER_CORPUS   # 3 x n, capped
    out = BS.collect("q", ["q"], {"textbook": lambda q: many}, n_results=10 ** 6)
    assert len(out["results"]) == BS.MAX_N


def test_pool_is_scored_in_batches_the_reranker_accepts():
    big = {c: (lambda q, c=c: [_c(c, f"{c}{i}") for i in range(200)]) for c in BS.CORPORA}
    sizes = []

    def scorer(question, docs):
        sizes.append(len(docs))
        return [float(i) for i in range(len(docs))]

    out = BS.collect("q", ["q"], big, n_results=100, scorer=scorer)
    assert sum(sizes) == 3 * BS.POOL_PER_CORPUS and max(sizes) <= BS.MAX_POOL and len(sizes) == 3
    assert out["reranked"] and len(out["results"]) == 100
    # a batch that comes back short fails the whole rerank softly
    out = BS.collect("q", ["q"], big, n_results=100, scorer=lambda q, d: [1.0] * (len(d) - 1))
    assert out["reranked"] is False and any("scores for" in n for n in out["notes"])


# --------------------------------------------------------------------------- units

def _p(corpus, key, file, section="", pages="", text="", hit="", **kw):
    return {"corpus": corpus, "key": (corpus, key), "unit": (corpus, file), "file": file, "title": "Book",
            "section": section, "pages": pages, "text": text, "hit": hit, "raw": {}, **kw}


def test_same_chapter_is_one_entry_with_the_other_sections_listed():
    def p(key, file, section, pages):
        return _p("textbook", key, file, section, pages, text=key)

    ch1 = [p("a1", "b/ch1.md", "Sec A", "p.1"), p("a2", "b/ch1.md", "Sec B", "p.9"),
           p("a3", "b/ch1.md", "Sec B", "p.9")]
    ch2 = [p("c1", "b/ch2.md", "Sec C", "p.20")]
    scores = {"a1": 0.1, "a2": 0.9, "a3": 0.5, "c1": 0.4}
    out = BS.collect("q", ["q", "p"], {"textbook": lambda q: ch1 + ch2 if q == "q" else ch1[1:2]},
                     n_results=10, scorer=lambda q, docs: [scores[d.split(chr(10))[-1]] for d in docs])
    assert [r["file"] for r in out["results"]] == ["b/ch1.md", "b/ch2.md"]
    assert out["n_candidates"] == 4 and out["n_units"] == 2
    first = out["results"][0]
    assert first["key"][1] == "a2" and first["n_parts"] == 3        # the best passage represents the chapter
    assert first["also"] == ["Sec B p.9", "Sec A p.1"]               # the others, best first, each once
    assert first["n_hits"] == 2                                       # phrasing "p" found a2
    text = BS.render("q", ["q", "p"], out)
    assert "also in this file: Sec B p.9; Sec A p.1" in text and "4 candidates pooled into 2 units" in text
    flat = BS.collect("q", ["q"], {"textbook": lambda q: ch1 + ch2}, n_results=10, merge=False)
    assert len(flat["results"]) == 4 and flat["n_units"] == 4


def test_merge_follows_fusion_order_when_not_reranked():
    cands = [_p("textbook", "x", "f1.md"), _p("textbook", "y", "f2.md"), _p("textbook", "z", "f1.md")]
    out = BS.collect("q", ["q"], {"textbook": lambda q: cands}, n_results=10)
    assert [r["file"] for r in out["results"]] == ["f1.md", "f2.md"] and out["results"][0]["n_parts"] == 2


def test_vault_sections_of_one_note_are_separate_units_but_subsections_merge():
    r = {"file": "52/N.md", "note": "N", "folder": "52", "section": "A > A1", "excerpt": "first",
         "parts": [{"section": "A > A1", "excerpt": "a1 text", "hit": "a1"},
                   {"section": "A > A2", "excerpt": "a2 text", "hit": "a2"},
                   {"section": "B", "excerpt": "b text", "hit": "b"}]}
    cands = BS.vault_candidates(r)
    assert [c["section"] for c in cands] == ["A > A1", "A > A2", "B"]
    assert [c["text"] for c in cands] == ["a1 text", "a2 text", "b text"] and cands[2]["hit"] == "b"
    assert cands[0]["unit"] == cands[1]["unit"] != cands[2]["unit"]
    out = BS.collect("q", ["q"], {"vault": lambda q: cands}, n_results=10)
    assert [c["section"] for c in out["results"]] == ["A > A1", "B"] and out["results"][0]["also"] == ["A > A2"]
    one = BS.vault_candidates({"file": "f.md", "note": "n", "section": "S", "excerpt": "e"})
    assert len(one) == 1 and one[0]["text"] == "e" and one[0]["unit"] == ("vault", "f.md", "S")


# --------------------------------------------------------------------------- excerpt at the hit

def test_excerpt_starts_one_line_above_the_matched_passage():
    text = "\n".join(f"line {i:02d} of the section" for i in range(40))
    hit = "line 20 of the section\nline 21 of the section"
    ex = BS.hit_excerpt(text, hit, 200)
    assert ex.startswith("…\nline 19 of the section\nline 20") and "line 00" not in ex
    short, long_ = BS.hit_excerpt(text, hit, 100), BS.hit_excerpt(text, hit, 400)
    assert long_.startswith(short.rstrip("…")) and short.endswith("…")       # n never moves the start
    assert BS.hit_excerpt(text, "line 00 of the section", 80) == BS.excerpt(text, 80)   # match at the head
    assert BS.hit_excerpt(text, "", 80) == BS.excerpt(text, 80)              # no hit known
    assert BS.hit_excerpt(text, "not in the text at all, really", 80) == BS.excerpt(text, 80)
    spaced = "x\n" * 3 + "alpha   beta\ngamma  delta epsilon zeta\nrest\n" + "y\n" * 3
    got = BS.hit_excerpt(spaced, "alpha beta gamma delta epsilon zeta", 100)   # whitespace differs: still found
    assert got.splitlines()[:3] == ["…", "x", "alpha   beta"]


def test_render_shows_the_hit_not_the_head():
    text = "\n".join(f"filler line {i}" for i in range(30)) + "\nTHE MATCH is here\nafter"
    c = _p("textbook", "a", "b/ch.md", "S", "", text=text, hit="THE MATCH is here")
    out = BS.collect("q", ["q"], {"textbook": lambda q: [c]})
    assert "THE MATCH is here" in BS.render("q", ["q"], out, excerpt_chars=120)
    assert "THE MATCH" not in BS.render("q", ["q"], out, excerpt_chars=120, at_hit=False)


# --------------------------------------------------------------------------- parallel search

def test_corpora_are_searched_at_the_same_time_and_order_is_kept():
    import threading
    import time
    barrier = threading.Barrier(3, timeout=10)         # only passes when all three searches run together
    seen = []

    def mk(corpus):
        def fn(q):
            if q == "q":
                barrier.wait()
            seen.append((corpus, q))
            return [_c(corpus, f"{corpus}-{q}")]
        return fn

    t0 = time.time()
    out = BS.collect("q", ["q", "p"], {c: mk(c) for c in BS.CORPORA}, n_results=10)
    assert time.time() - t0 < 8 and len(seen) == 6
    assert list(out["per_corpus"]) == list(BS.CORPORA)          # results are collected in corpus order
    for c in BS.CORPORA:                                # one corpus: its phrasings stay in order
        assert [q for cc, q in seen if cc == c] == ["q", "p"]
    seen.clear()
    BS.collect("q", ["p"], {c: (lambda q, c=c: seen.append(c) or []) for c in BS.CORPORA}, parallel=False)
    assert seen == list(BS.CORPORA)                     # serial: corpus order


# --------------------------------------------------------------------------- render

def test_render_shape():
    out = BS.collect("q", ["q", "p"], _searchers(), n_results=10, scorer=lambda q, d: list(range(len(d))))
    text = BS.render("q", ["q", "p"], out, roots={"textbook": "/books", "lecture": "", "vault": ""})
    assert text.startswith('# broad_search: "q" — 5 passages (2 textbook, 1 lecture, 2 vault)')
    assert "ordered by the cross-encoder" in text
    assert "textbook files are relative to `/books`" in text and "lecture files" not in text
    assert "[vault] [[v1]]" in text and "[textbook] **tb2**" in text
    assert "(tb2.md)" in text and "hit 2/2" in text
    assert "   vault text" in text


def test_render_excerpt_cap_not_reranked_note_and_empty():
    long = _c("textbook", "a", "word " * 400)
    out = BS.collect("q", ["q"], {"textbook": lambda q: [long]}, n_results=5)
    text = BS.render("q", ["q"], out, excerpt_chars=50)
    assert "not reranked" in text
    ex = [ln for ln in text.splitlines() if ln.startswith("   word")][0]
    assert len(ex.strip()) <= 51 and ex.endswith("…")
    empty = BS.collect("q", ["q"], {"textbook": lambda q: []}, n_results=5)
    assert BS.render("q", ["q"], empty).startswith('No passages found for "q"')
    assert "   word" not in BS.render("q", ["q"], out, excerpt_chars=0)


def test_excerpt_keeps_lines_and_cuts_as_a_prefix():
    text = "## Criteria\n\n- first   \n- second\n\n\n| a | b |\n"
    assert BS.excerpt(text, 500) == "## Criteria\n- first\n- second\n| a | b |"
    assert BS.excerpt(text, 20).endswith("…")
    full = "\n".join(f"line {i} of the passage" for i in range(100))
    short, long_ = BS.excerpt(full, 300), BS.excerpt(full, 800)
    assert long_.startswith(short.rstrip("…")) and short.endswith("…") and len(short) <= 301
    out = BS.collect("q", ["q"], {"textbook": lambda q: [_c("textbook", "a", "l1\nl2")]})
    assert "   l1\n   l2" in BS.render("q", ["q"], out, excerpt_chars=100)


def test_normalize_raw_results():
    p = BS.normalize_passage({"parent_id": "P1", "file": "b/c.md", "book": "Book", "section_path": "A > B",
                              "parent_text": "long parent", "text": "child", "printed_page_start": 7,
                              "printed_page_end": 9}, "textbook")
    assert p["key"] == ("textbook", "P1") and p["text"] == "long parent" and p["pages"] == "p.7-9"
    assert p["section"] == "A > B"
    v = BS.normalize_vault({"file": "52/N.md", "note": "N", "section": "S", "folder": "52", "excerpt": "ex"})
    assert v["key"] == ("vault", "52/N.md", "S") and v["text"] == "ex" and v["title"] == "N"


# --------------------------------------------------------------------------- example rewrite command

def test_example_rewrite_script_parses_like_the_server():
    spec = importlib.util.spec_from_file_location(
        "rw_example", Path(__file__).resolve().parents[2] / "examples" / "rewrite_queries_anthropic.py")
    rw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rw)
    text = "1. 膀胱管理\n- neurogenic bladder\n\nclean intermittent catheterization"
    assert rw.parse(text, 8) == BS.parse_rewrites(text, 8)
    assert "QUESTION: 睡不好" in rw.build_prompt("睡不好", 5) and "Write 5 different" in rw.build_prompt("睡不好", 5)


# --------------------------------------------------------------------------- MCP wiring

if mcp_server is not None:
    import contextlib

    def _tb_row(pid, file, text, section="Sec"):
        return {"parent_id": pid, "file": file, "book": "Book", "section": section, "section_path": section,
                "parent_text": text, "text": text[:30], "page_start": 3, "page_end": 3, "meta": {}}

    @contextlib.contextmanager
    def _patched(*, lecture=True, vault=True, rerank=True, rewrite_cmd=""):
        calls = {"textbook": [], "lecture": [], "vault": [], "score": []}

        def tb_raw(arguments, ctx=None, corpus="textbook"):
            calls[corpus].append(dict(arguments))
            q = arguments["query"]
            return [_tb_row(f"{corpus}-{q}-1", f"{corpus}/x1.md", f"{corpus} passage about {q}"),
                    _tb_row(f"{corpus}-shared", f"{corpus}/shared.md", f"{corpus} shared passage")]

        def vault_raw(arguments, ctx=None):
            calls["vault"].append(dict(arguments))
            row = {"file": "52Med/N.md", "note": "N", "section": "H", "folder": "52Med",
                   "excerpt": "vault excerpt " + arguments["query"]}
            if arguments.get("split_sections"):
                row["parts"] = [{"section": "H", "excerpt": row["excerpt"], "hit": "excerpt"},
                                {"section": "Other", "excerpt": "second section text", "hit": "second"}]
            return {"results": [row]}

        def score(q, docs, max_length=512):
            calls["score"].append((q, len(docs)))
            return [float(len(d)) for d in docs], {}

        names = {"_textbook_search_v2_raw": tb_raw, "_vault_search_raw": vault_raw,
                 "lecture_enabled": lambda: lecture, "VAULT_PATH": Path("x") if vault else None,
                 "BROAD_REWRITE_CMD": rewrite_cmd, "TEXTBOOK_RERANK": True}
        saved = {n: getattr(mcp_server, n) for n in names}
        saved_rr = (mcp_server.RR.enabled, mcp_server.RR.score)
        for n, v in names.items():
            setattr(mcp_server, n, v)
        mcp_server.RR.enabled = lambda: rerank
        mcp_server.RR.score = score
        try:
            yield calls
        finally:
            for n, v in saved.items():
                setattr(mcp_server, n, v)
            mcp_server.RR.enabled, mcp_server.RR.score = saved_rr

    def test_tool_is_registered_with_a_question_schema():
        t = next(t for t in mcp_server.TOOLS if t["name"] == "broad_search")
        assert t["inputSchema"]["required"] == ["question"]
        assert t["inputSchema"]["properties"]["n_results"]["default"] == BS.DEFAULT_N

    def test_tool_description_tells_the_caller_to_fill_queries_and_terms():
        t = next(t for t in mcp_server.TOOLS if t["name"] == "broad_search")
        d = t["description"]
        assert "fill in both `queries` and `terms`" in d and "Haiku" in d
        props = t["inputSchema"]["properties"]
        assert "Fill in on every call" in props["queries"]["description"]
        assert "Fill in on every call" in props["terms"]["description"]

    def test_tool_description_says_when_to_call_it():
        d = next(t for t in mcp_server.TOOLS if t["name"] == "broad_search")["description"]
        assert "When to call it" in d and "Haiku-class" in d and "list everything" in d

    def test_one_call_searches_every_corpus_with_every_phrasing():
        with _patched() as calls:
            text = mcp_server.handle_tool_call("broad_search", {
                "question": "Q0", "queries": ["Q1", "Q2"], "n_results": 20})
        assert [c["query"] for c in calls["textbook"]] == ["Q0", "Q1", "Q2"]
        assert [c["query"] for c in calls["lecture"]] == ["Q0", "Q1", "Q2"]
        assert [c["query"] for c in calls["vault"]] == ["Q0", "Q1", "Q2"]
        assert all(c["rerank"] is False and c["n_results"] == BS.PER_QUERY_N for c in calls["textbook"])
        assert calls["vault"][0]["include_excerpt"] is True
        # 3 phrasings: 3 own + 1 shared passage per passage corpus, and the note's 2 sections
        assert calls["score"] == [("Q0", 4 + 4 + 2)]
        assert calls["vault"][0]["sections_per_note"] == BS.VAULT_SECTIONS and calls["vault"][0]["split_sections"]
        assert "[vault] [[N]] · Other" in text and "second section text" in text
        assert text.count("(textbook/x1.md)") == 1 and "also in this file" in text   # same chapter: one entry
        assert text.startswith('# broad_search: "Q0"')
        assert "[textbook] **Book**" in text and "[lecture]" in text and "[vault] [[N]]" in text
        assert "hit 3/3" in text                      # the shared passage and the vault note: every phrasing
        assert "(textbook/shared.md)" in text and "(52Med/N.md)" in text
        assert "ordered by the cross-encoder" in text

    def test_no_queries_and_no_rewrite_command_searches_the_question_alone():
        with _patched() as calls:
            text = mcp_server.handle_tool_call("broad_search", {"question": "only"})
        assert len(calls["textbook"]) == 1
        assert "only the question was searched" in text

    def test_rewrite_command_supplies_the_phrasings():
        cmd = _script("import sys\nsys.stdin.read()\nprint('alpha')\nprint('beta')\n")
        with _patched(rewrite_cmd=cmd) as calls:
            mcp_server.handle_tool_call("broad_search", {"question": "Q0"})
            assert [c["query"] for c in calls["textbook"]] == ["Q0", "alpha", "beta"]
        with _patched(rewrite_cmd=cmd) as calls:                       # rewrite:false and own queries win
            mcp_server.handle_tool_call("broad_search", {"question": "Q0", "rewrite": False})
            assert len(calls["textbook"]) == 1
            mcp_server.handle_tool_call("broad_search", {"question": "Q0", "queries": ["mine"]})
            assert [c["query"] for c in calls["textbook"]][-2:] == ["Q0", "mine"]

    def test_corpora_filter_and_missing_vault():
        with _patched() as calls:
            mcp_server.handle_tool_call("broad_search", {"question": "Q", "corpora": ["textbook"]})
        assert calls["textbook"] and not calls["lecture"] and not calls["vault"]
        with _patched(vault=False, lecture=False) as calls:
            text = mcp_server.handle_tool_call("broad_search", {"question": "Q"})
        assert calls["textbook"] and not calls["vault"] and "[textbook]" in text

    def test_reranker_unavailable_still_answers():
        with _patched(rerank=False) as calls:
            text = mcp_server.handle_tool_call("broad_search", {"question": "Q", "queries": ["P"]})
        assert not calls["score"] and "not reranked" in text and "[textbook]" in text

    def test_bad_input_and_nothing_searchable_return_errors():
        assert "needs a `question`" in json.loads(mcp_server.handle_tool_call("broad_search", {}))["error"]
        assert "integers" in json.loads(mcp_server.handle_tool_call(
            "broad_search", {"question": "Q", "n_results": "many"}))["error"]
        with _patched(lecture=False, vault=False) as calls:
            err = json.loads(mcp_server.handle_tool_call("broad_search", {"question": "Q", "corpora": ["vault"]}))
        assert err["error"] == "no corpus could be searched" and not calls["textbook"]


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
