"""Every result row says which retrieval found it, and at what rank.

`similarity` is a cosine. A row that only the full-text (BM25) side of a hybrid
search found -- an exact drug name, a dose, an abbreviation -- usually sits far
from the query in vector space, so its cosine is low by design. A client that
reads `similarity` as relevance drops exactly those rows. These tests pin the
additive fields that let a client tell them apart:

  retrieved_by   ["vector"], ["fts"], ["vector", "fts"], ["graph"], ["vector", "graph"]
  vector_rank / fts_rank / graph_rank   1-based rank on that leg, only for legs present

and that `similarity` itself is unchanged.

Real LanceDB tables, stubbed embedder. Run under pytest.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("VAULT_PATH", tempfile.mkdtemp(prefix="vsearch_test_vault_"))

lancedb = pytest.importorskip("lancedb")
import mcp_server  # noqa: E402

DIM = 4
Q = [1.0, 0.0, 0.0, 0.0]
N_FILLER = 40          # more than any fetch limit used below: the far row never
                       # reaches the vector leg, so only the full-text leg finds it


def _unit(v):
    s = sum(x * x for x in v) ** 0.5
    return [x / s for x in v]


def _filler_vec(i):
    # close to Q, slowly drifting away; none of them says the term
    return _unit([1.0, 0.05 + 0.01 * i, 0.0, 0.0])


BOTH_VEC = _unit([1.0, 0.01, 0.0, 0.0])        # nearest by vector AND says the term
EXACT_VEC = _unit([0.2, 0.98, 0.0, 0.0])       # far by vector (cosine ~0.2), says the term


class _Emb:
    def __init__(self, *a, **k):
        pass

    def embed(self, model, input, options=None, keep_alive=None):
        return {"embeddings": [Q for _ in input]}


# --- vault (v2 tables) ---------------------------------------------------------

def _vrow(note, pid, vec, text):
    return {"vector": vec, "parent_id": pid, "file": f"Clinical/{note}.md", "note": note,
            "section_path": f"{note} > S", "folder": "Clinical", "tags": "",
            "mtime": 0.0, "text": text}


VAULT_ROWS = (
    [_vrow("Both", "b1", BOTH_VEC, "ULNT1 median nerve bias, see the upper limb chapter")]
    + [_vrow(f"Filler{i:02d}", f"f{i}", _filler_vec(i), "general nerve mobilisation overview")
       for i in range(N_FILLER)]
    + [_vrow("Exact", "e1", EXACT_VEC, "ULNT1 ULNT1 test")]
)


@pytest.fixture
def vault_env(monkeypatch):
    tmp = tempfile.mkdtemp(prefix="vsearch_src_")
    tbl = lancedb.connect(tmp).create_table("vault_chunks_v2", VAULT_ROWS, mode="overwrite")
    tbl.create_fts_index("text", use_tantivy=False, replace=True)
    monkeypatch.setattr(mcp_server, "get_vault_chunks_table", lambda: tbl)
    monkeypatch.setattr(mcp_server, "get_ollama", lambda: _Emb())
    monkeypatch.setattr(mcp_server, "fetch_vault_parents", lambda ids: {})
    monkeypatch.setattr(mcp_server, "vault_v2_active", lambda: True)
    monkeypatch.setattr(mcp_server, "get_graph", lambda: {})
    monkeypatch.setattr(mcp_server, "SCOPE_MAP_PATH", Path(tmp) / "none.json")
    monkeypatch.setattr(mcp_server, "DEFAULT_SCOPE_ENV", "")
    yield tbl
    shutil.rmtree(tmp, ignore_errors=True)


def _vault(**args):
    out = mcp_server._vault_search_raw({"query": "ULNT1", "n_results": 3,
                                        "boost_recent": False, **args})
    return {r["note"]: r for r in out["results"]}


def test_vault_hybrid_tags_each_leg(vault_env):
    res = _vault(retrieval="hybrid")
    assert {"Both", "Exact"} <= set(res), list(res)
    exact, both = res["Exact"], res["Both"]
    filler = next(r for n, r in res.items() if n.startswith("Filler"))

    # FTS-only: the exact-term row the vector leg never saw
    assert exact["retrieved_by"] == ["fts"]
    assert isinstance(exact["fts_rank"], int) and exact["fts_rank"] >= 1
    assert "vector_rank" not in exact
    assert 0.15 < exact["similarity"] < 0.3          # still the (low) cosine

    # both legs
    assert both["retrieved_by"] == ["vector", "fts"]
    assert both["vector_rank"] == 1
    assert isinstance(both["fts_rank"], int) and both["fts_rank"] >= 1
    assert both["fts_rank"] != exact["fts_rank"]

    # vector only
    assert filler["retrieved_by"] == ["vector"]
    assert isinstance(filler["vector_rank"], int) and filler["vector_rank"] >= 2
    assert "fts_rank" not in filler

    assert not any(k.startswith("_") for r in res.values() for k in r)


def test_vault_similarity_unchanged_by_the_tags(vault_env):
    """The cosine a hybrid row reports equals the one vector search reports."""
    vec = _vault(retrieval="vector", n_results=3)
    hyb = _vault(retrieval="hybrid")
    for note in set(vec) & set(hyb):
        assert hyb[note]["similarity"] == pytest.approx(vec[note]["similarity"], abs=1e-4)


def test_vault_vector_mode_tags_vector(vault_env):
    res = _vault()
    assert all(r["retrieved_by"] == ["vector"] for r in res.values())
    assert sorted(r["vector_rank"] for r in res.values())[0] == 1
    assert "Exact" not in res


def test_vault_hybrid_fallback_is_labelled_vector(vault_env, monkeypatch):
    monkeypatch.setattr(mcp_server, "VAULT_FTS_COLUMN", "no_such_column")
    res = _vault(retrieval="hybrid")
    assert "Exact" not in res
    assert all(r["retrieved_by"] == ["vector"] for r in res.values())


def test_vault_markdown_shows_the_leg(vault_env):
    out = mcp_server._vault_search({"query": "ULNT1", "n_results": 3, "boost_recent": False,
                                    "retrieval": "hybrid"})
    line = next(l for l in out.splitlines() if "[[Exact]]" in l)
    assert line.endswith("via fts #%d" % _vault(retrieval="hybrid")["Exact"]["fts_rank"]), line
    assert "sim 0." in line
    both = next(l for l in out.splitlines() if "[[Both]]" in l)
    assert "via vector #1 + fts #" in both
    assert "not a relevance score" in out          # one legend line for the reader


# --- textbook ----------------------------------------------------------------

def _trow(i, book, text, vec):
    return {"id": f"c{i}", "vector": vec, "text": text, "parent_id": f"p{i}",
            "file": f"{book}/c.md", "book": book, "chapter": "Ch", "section_path": "",
            "section_path_raw": "", "page_start": 10, "page_end": 11, "chunk_kind": "body",
            "chunk_idx": 0, "n_siblings": 1, "token_count": 50, "heading_origin": "H2",
            "figure_ids": [], "has_figure_ref": False, "chunking_version": "v2.1",
            "embedding_model": "m", "query_template_version": "q", "indexing_signature": "s",
            "mtime": 0.0}


@pytest.fixture
def tb_db(monkeypatch, tmp_path):
    # Its own temp database: never the configured TEXTBOOK_DB_PATH, which a
    # developer's config may point at a real index.
    monkeypatch.setattr(mcp_server.ollama, "Client", _Emb)
    path = tmp_path / "textbook_db"
    path.mkdir()
    monkeypatch.setattr(mcp_server, "TEXTBOOK_DB_PATH", path)
    db = lancedb.connect(str(path))
    rows = ([_trow(0, "BookBoth", "[B]\ndantrolene 25 mg qid, then titrate", BOTH_VEC)]
            + [_trow(i + 1, f"Book{i:02d}", "[B]\nspasticity general overview", _filler_vec(i))
               for i in range(N_FILLER)]
            + [_trow(99, "BookExact", "[B]\ndantrolene dantrolene 25 mg", EXACT_VEC)])
    t = db.create_table("textbook_chunks", data=rows)
    t.create_fts_index("text", use_tantivy=False, replace=True)
    db.create_table("textbook_parents", data=[
        {"parent_id": r["parent_id"], "text": "parent " + r["text"], "file": r["file"],
         "book": r["book"], "chapter": "Ch", "section_path": "", "section_path_raw": "",
         "page_start": 10, "page_end": 11, "token_count": 5, "heading_origin": "H2",
         "figure_ids": [], "has_figure_ref": False, "chunking_version": "v",
         "embedding_model": "m", "query_template_version": "q", "indexing_signature": "s",
         "mtime": 0.0, "vector": EXACT_VEC} for r in rows])
    yield db
    shutil.rmtree(path, ignore_errors=True)


def _tb(**args):
    args.setdefault("query", "dantrolene")
    args.setdefault("rerank", False)
    return {r["book"]: r for r in mcp_server._textbook_search_v2_raw(args)}


def test_textbook_hybrid_tags_each_leg(tb_db):
    res = _tb(retrieval="hybrid", n_results=3)
    assert {"BookBoth", "BookExact"} <= set(res), list(res)
    exact, both = res["BookExact"], res["BookBoth"]
    filler = next(r for b, r in res.items() if b.startswith("Book0"))
    assert exact["retrieved_by"] == ["fts"] and "vector_rank" not in exact
    assert 0.15 < exact["similarity"] < 0.3
    assert both["retrieved_by"] == ["vector", "fts"] and both["vector_rank"] == 1
    assert filler["retrieved_by"] == ["vector"] and "fts_rank" not in filler


def test_textbook_fts_and_vector_modes(tb_db):
    fts = _tb(retrieval="fts", n_results=3)
    assert fts and all(r["retrieved_by"] == ["fts"] for r in fts.values())
    assert sorted(r["fts_rank"] for r in fts.values())[0] == 1
    vec = _tb(retrieval="vector", n_results=3)
    assert all(r["retrieved_by"] == ["vector"] for r in vec.values())
    assert "BookExact" not in vec


def test_textbook_markdown_and_chat_context_show_the_leg(tb_db):
    import api_server
    rows = list(_tb(retrieval="hybrid", n_results=3).values())
    md = mcp_server.format_textbook_markdown(rows, "dantrolene")
    head = next(l for l in md.splitlines() if "**BookExact**" in l)
    assert " · sim 0." in head and " · via fts #" in head, head
    ctx = api_server.format_chat_context({"textbook": rows})
    head = next(l for l in ctx.splitlines() if "BookExact" in l)
    assert "(sim=0." in head and head.split(")", 1)[1].startswith(" via fts #"), head


def test_rerank_info_reaches_the_reader():
    r = {"book": "B", "file": "B/c.md", "similarity": 0.3, "retrieved_by": ["fts"],
         "fts_rank": 4, "rerank_score": 1.84, "rank_before_rerank": 7}
    md = mcp_server.format_textbook_markdown([r], "q")
    head = md.splitlines()[next(i for i, l in enumerate(md.splitlines()) if "**B**" in l)]
    assert head.endswith("via fts #4 · reranked from #7"), head
    assert "1.84" not in md          # the raw logit stays in the JSON, not in front of the model


# --- graph neighbours (vault_similar) -----------------------------------------

def test_vault_similar_tags_graph_rows(vault_env, monkeypatch):
    # "Exact" is linked from "Both"; it is far by vector and outside the top-N.
    graph = {"adjacency": {"Both": ["Exact"], "Exact": ["Both"]},
             "metadata": {"Exact": {"folder": "Clinical", "file": "Clinical/Exact.md"}}}
    monkeypatch.setattr(mcp_server, "get_graph", lambda: graph)
    rows = mcp_server.similar_rows("Both", 10, mcp_server.get_vault_chunks_table(), None)
    by = {r["note"]: r for r in rows}
    assert by["Exact"]["retrieved_by"] == ["graph"]
    assert by["Exact"]["graph_rank"] == 1 and "vector_rank" not in by["Exact"]
    assert 0.15 < by["Exact"]["similarity"] < 0.3
    sem = next(r for n, r in by.items() if n.startswith("Filler"))
    assert sem["retrieved_by"] == ["vector"] and sem["vector_rank"] >= 1
    assert not any(k in r for r in rows for k in ("fused", "_rank_score", "mtime"))
    md = mcp_server.handle_tool_call("vault_similar", {"note_name": "Both", "n_results": 10})
    line = next(l for l in md.splitlines() if "[[Exact]]" in l)
    assert line.endswith(" · via graph #1"), line
    assert mcp_server.SIM_LEGEND in md


def test_api_similar_tags_graph_rows(vault_env, monkeypatch):
    import api_server
    graph = {"adjacency": {"Both": ["Exact"], "Exact": ["Both"]},
             "metadata": {"Exact": {"folder": "Clinical", "file": "Clinical/Exact.md"}}}
    monkeypatch.setattr(api_server, "get_vault_chunks_table", lambda: vault_env)
    monkeypatch.setattr(api_server, "vault_v2_active", lambda: True)
    monkeypatch.setattr(api_server, "_get_graph", lambda: graph)
    rows = api_server.similar(note_name="Both", n_results=10)["results"]
    by = {r["note"]: r for r in rows}
    assert by["Exact"]["retrieved_by"] == ["graph"] and by["Exact"]["graph_rank"] == 1
    assert 0.15 < by["Exact"]["similarity"] < 0.3
    sem = next(r for n, r in by.items() if n.startswith("Filler"))
    assert sem["retrieved_by"] == ["vector"] and sem["vector_rank"] >= 1
    assert not any(k in r for r in rows for k in ("fused", "_rank_score", "mtime"))


def test_api_search_rows_say_vector(vault_env, monkeypatch):
    import api_server
    monkeypatch.setattr(api_server, "vault_v2_active", lambda: True)
    monkeypatch.setattr(api_server, "_get_graph", lambda: {})
    rows = api_server.search(query="ULNT1", n_results=5, folder=None)["results"]
    assert rows and all(r["retrieved_by"] == ["vector"] for r in rows)
    assert all(isinstance(r["vector_rank"], int) for r in rows)


def test_eval_parsers_read_the_tagged_output(tb_db):
    """The eval harness parses these formats (eval/adapters.py): the new tags must
    not shift sim, pages or file, and must come back as `via`."""
    import api_server
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
    import adapters
    rows = mcp_server._textbook_search_v2_raw(
        {"query": "dantrolene", "retrieval": "hybrid", "n_results": 3, "rerank": False})
    parsed = adapters.parse_textbook_markdown(mcp_server.format_textbook_markdown(rows, "q"))
    assert [(p["file"], p["page_start"], p["page_end"], p["sim"]) for p in parsed] == [
        (r["file"], r["page_start"], r["page_end"], round(r["similarity"], 2)) for r in rows]
    assert [p["via"] for p in parsed] == [mcp_server.via_token(r)[4:] for r in rows]
    ctx = adapters.parse_chat_context(api_server.format_chat_context({"textbook": rows}))
    assert [(c["file"], c["sim"], c["via"]) for c in ctx] == [
        (r["file"], round(r["similarity"], 2), mcp_server.via_token(r)[4:]) for r in rows]
