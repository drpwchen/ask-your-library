"""How much text a result list carries: the first FULL_RESULTS results whole, the rest a short
excerpt from the match; the same results either way. Also: vault_search's entities / relations
blocks only on request."""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("VAULT_PATH", tempfile.mkdtemp(prefix="vsearch_test_vault_"))

import mcp_server as M  # noqa: E402


def _tb_row(i, parent, child, **kw):
    return {"file": f"Book/ch{i}.md", "book": "Book", "section": f"S{i}", "section_path": f"S{i}",
            "page_start": i, "page_end": i, "similarity": 0.5, "parent_text": parent,
            "text": f"[Book — ch{i}]\n{child}", "meta": {}, **kw}


def _rows(n=5):
    out = []
    for i in range(1, n + 1):
        parent = f"HEAD{i} " + "filler words here. " * 60 + f"\nline before\nMATCHED PASSAGE {i} with enough words in it\n" + ("tail " * 50).strip()
        out.append(_tb_row(i, parent, f"MATCHED PASSAGE {i} with enough words in it"))
    return out


def test_first_results_whole_rest_short_from_the_match():
    rows = _rows(5)
    text = M.format_textbook_markdown(rows, "q", full_results=3, excerpt_chars=120)
    for i in (1, 2, 3):
        assert rows[i - 1]["parent_text"] in text
    for i in (4, 5):
        assert rows[i - 1]["parent_text"] not in text
        assert f"MATCHED PASSAGE {i}" in text          # the excerpt starts at the match
        assert f"HEAD{i}" not in text
    assert "full_parent=true" in text                  # says how to get the rest
    for i in range(1, 6):                              # every result is still listed
        assert f"Book/ch{i}.md" in text


def test_default_rendering_is_unchanged_without_full_results():
    rows = _rows(5)
    text = M.format_textbook_markdown(rows, "q")
    for r in rows:
        assert r["parent_text"] in text
    assert "full_parent=true" not in text


def test_table_units_always_come_whole():
    rows = _rows(4)
    rows[3]["table_id"] = "t1"
    text = M.format_textbook_markdown(rows, "q", full_results=1, excerpt_chars=50)
    assert rows[3]["parent_text"] in text
    assert rows[1]["parent_text"] not in text


def test_short_section_is_not_marked_as_cut():
    rows = [_tb_row(i, f"short section {i}", f"short section {i}") for i in range(1, 5)]
    text = M.format_textbook_markdown(rows, "q", full_results=1, excerpt_chars=300)
    assert "full_parent=true" not in text
    assert all(f"short section {i}" in text for i in range(1, 5))


def test_tool_wrapper_uses_the_config_and_full_parent_turns_it_off(monkeypatch):
    rows = _rows(5)
    monkeypatch.setattr(M, "_textbook_search_v2_raw", lambda args, ctx=None, corpus="textbook": [dict(r) for r in rows])
    monkeypatch.setattr(M, "textbook_corpus_root", lambda *a, **k: "")
    monkeypatch.setattr(M, "FULL_RESULTS", 2)
    short = M._textbook_search_v2({"query": "q"})
    assert rows[2]["parent_text"] not in short and rows[1]["parent_text"] in short
    full = M._textbook_search_v2({"query": "q", "full_parent": True})
    assert all(r["parent_text"] in full for r in rows)
    monkeypatch.setattr(M, "FULL_RESULTS", 0)
    old = M._textbook_search_v2({"query": "q"})
    assert all(r["parent_text"] in old for r in rows)


def _vault_out():
    res = [{"note": f"N{i}", "file": f"52/N{i}.md", "section": "s", "folder": "52", "similarity": 0.5,
            "excerpt": f"SECTION{i} " + "word " * 200} for i in range(1, 5)]
    return {"results": res, "graph_linked": ["G1"], "scope": "all",
            "entities": [{"note": "N1", "entities": [{"name": "ENTITYX", "type": "condition"}]}],
            "relations": [{"from": "A", "type": "treats", "to": "RELY"}]}


def test_vault_graph_details_only_on_request(monkeypatch):
    monkeypatch.setattr(M, "_vault_search_raw", lambda args, ctx=None: _vault_out())
    plain = M._vault_search({"query": "q"})
    assert "ENTITYX" not in plain and "RELY" not in plain
    assert "[[G1]]" in plain                          # graph-linked titles stay
    full = M._vault_search({"query": "q", "include_graph_details": True})
    assert "ENTITYX" in full and "RELY" in full


def test_vault_excerpts_whole_for_the_first_notes_only(monkeypatch):
    out = _vault_out()
    monkeypatch.setattr(M, "_vault_search_raw", lambda args, ctx=None: out)
    monkeypatch.setattr(M, "FULL_RESULTS", 2)
    text = M._vault_search({"query": "q", "include_excerpt": True})
    for i, r in enumerate(out["results"], 1):
        assert f"SECTION{i}" in text
        assert (r["excerpt"] in text) == (i <= 2)
    assert "open the note" in text


def test_vault_search_schema_offers_graph_details():
    vs = next(t for t in M.TOOLS if t["name"] == "vault_search")
    assert "include_graph_details" in vs["inputSchema"]["properties"]


def test_vault_short_excerpt_starts_at_the_match(monkeypatch):
    out = _vault_out()
    hit = "THE MATCHED VAULT PASSAGE with enough words"
    out["results"][3]["excerpt"] = "HEADLINE\n" + "intro words. " * 80 + "\nline above\n" + hit + "\nmore"
    out["results"][3]["hit"] = hit
    monkeypatch.setattr(M, "_vault_search_raw", lambda args, ctx=None: out)
    monkeypatch.setattr(M, "FULL_RESULTS", 2)
    text = M._vault_search({"query": "q", "include_excerpt": True})
    assert hit in text and "HEADLINE" not in text
