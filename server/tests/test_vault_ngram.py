"""The n-gram full-text column `text_ng` (3.5.0) and what follows the settings.

- vault_indexer_v2 writes `text_ng` and builds its n-gram index on a new table,
  keeps writing (without it) to a table built before 3.5.0, and
  `--migrate-ngram` upgrades such a table in place.
- A hybrid vault search picks `text_ng` when the table has it ("auto"), and
  says how to fix it when it does not.
- /api/search follows VAULT_SEARCH_VAULT_RETRIEVAL; the chat context can quote
  more sections per note than vault_search does.

Real LanceDB tables, stubbed embedder. Run directly or under pytest.
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("VAULT_PATH", tempfile.mkdtemp(prefix="vsearch_test_vault_"))

import contextlib  # noqa: E402

import lancedb  # noqa: E402
import pyarrow as pa  # noqa: E402
import pytest  # noqa: E402

import mcp_server  # noqa: E402
import vault_indexer_v2 as v2  # noqa: E402
from config import VAULT_NGRAM_FTS_PARAMS  # noqa: E402

Q = [1.0, 0.0, 0.0, 0.0]

# "Close" is nearest by vector and never contains the term; "Exact" is far by
# vector and the only row containing 神經 -- inside a longer run of Chinese, so
# the word tokenizer (which splits on spaces and punctuation) never sees it.
ROWS = [
    {"vector": [0.99, 0.14, 0.0, 0.0], "parent_id": "c1", "note": "Close",
     "text": "肩關節夾擠症候群的評估與治療"},
    {"vector": [0.95, 0.31, 0.0, 0.0], "parent_id": "m1", "note": "Middle",
     "text": "膝關節退化的復健運動"},
    {"vector": [0.20, 0.98, 0.0, 0.0], "parent_id": "e1", "note": "Exact",
     "text": "坐骨神經痛的鑑別診斷"},
]


def _rows(with_ng: bool):
    out = []
    for r in ROWS:
        row = {**r, "file": f"Clinical/{r['note']}.md", "section_path": r["note"],
               "folder": "Clinical", "tags": "", "mtime": 0.0}
        if with_ng:
            row["text_ng"] = r["text"]
        out.append(row)
    return out


class _QEmb:
    def embed(self, model, input, options=None, **kw):
        return {"embeddings": [Q for _ in input]}


@contextlib.contextmanager
def _search_env(with_ng=True, ng_index=True, text_index=True):
    db = lancedb.connect(tempfile.mkdtemp(prefix="vsearch_ng_"))
    tbl = db.create_table("vault_chunks_v2", _rows(with_ng), mode="overwrite")
    if text_index:
        tbl.create_fts_index("text", use_tantivy=False, replace=True)
    if with_ng and ng_index:
        tbl.create_fts_index("text_ng", replace=True, **VAULT_NGRAM_FTS_PARAMS)
    names = ("get_vault_chunks_table", "get_ollama", "fetch_vault_parents",
             "vault_v2_active", "get_graph", "SCOPE_MAP_PATH", "DEFAULT_SCOPE_ENV")
    saved = {n: getattr(mcp_server, n) for n in names}
    mcp_server.get_vault_chunks_table = lambda: tbl
    mcp_server.get_ollama = lambda: _QEmb()
    mcp_server.fetch_vault_parents = lambda ids: {}
    mcp_server.vault_v2_active = lambda: True
    mcp_server.get_graph = lambda: {}
    mcp_server.SCOPE_MAP_PATH = Path(tempfile.mkdtemp()) / "none.json"
    mcp_server.DEFAULT_SCOPE_ENV = ""
    try:
        yield tbl
    finally:
        for n, v in saved.items():
            setattr(mcp_server, n, v)


def _hybrid(query="神經", n=3):
    return [r["note"] for r in mcp_server._vault_search_raw(
        {"query": query, "n_results": n, "boost_recent": False, "retrieval": "hybrid"})["results"]]


# --- search side -----------------------------------------------------------------

def test_auto_picks_text_ng_when_present():
    with _search_env() as tbl:
        assert mcp_server.vault_fts_column(tbl) == ("text_ng", None)


def test_auto_falls_back_to_text_and_says_how_to_migrate():
    with _search_env(with_ng=False) as tbl:
        col, note = mcp_server.vault_fts_column(tbl)
    assert col == "text"
    assert "--migrate-ngram" in note


def test_text_ng_without_its_index_is_reported():
    with _search_env(ng_index=False) as tbl:
        col, note = mcp_server.vault_fts_column(tbl)
    assert col == "text_ng"
    assert "no full-text index" in note and "--migrate-ngram" in note


def test_ngram_hybrid_finds_a_chinese_term_the_word_index_misses():
    with _search_env():
        ng = _hybrid()
    with _search_env(with_ng=False):
        words = _hybrid()
    assert ng.index("Exact") == 0, ng
    assert words.index("Exact") == 2, words       # vector order: Close, Middle, Exact


def test_vector_default_ignores_text_ng():
    with _search_env():
        res = mcp_server._vault_search_raw({"query": "神經", "n_results": 3,
                                            "boost_recent": False})["results"]
    assert [r["note"] for r in res] == ["Close", "Middle", "Exact"]


def test_no_internal_keys_leave_the_server():
    for kw in ({}, {"with_ng": False}, {"ng_index": False}):
        with _search_env(**kw):
            res = mcp_server._vault_search_raw(
                {"query": "神經", "n_results": 3, "retrieval": "hybrid"})["results"]
        assert res and not any(k.startswith("_") for r in res for k in r), (kw, res)


def test_search_log_records_column_and_note(tmp_path, monkeypatch):
    logged = []
    monkeypatch.setattr(mcp_server, "_log", lambda lg, entry, ctx=None: logged.append(entry))
    with _search_env(with_ng=False):
        _hybrid()
    with _search_env():
        _hybrid()
    assert logged[0]["fts_column"] == "text" and "--migrate-ngram" in logged[0]["fts_note"]
    assert logged[1]["fts_column"] == "text_ng" and logged[1]["fts_note"] is None


# --- indexer side ----------------------------------------------------------------

class _DocEmb:
    def embed(self, model, input, options=None, keep_alive=None):
        return {"embeddings": [[1.0] + [0.0] * (v2.EMBEDDING_DIM - 1) for _ in input]}


@pytest.fixture
def indexer_env(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    (vault / "Clinical").mkdir(parents=True)
    db = tmp_path / "db"
    monkeypatch.setattr(v2, "VAULT_PATH", vault)
    monkeypatch.setattr(v2, "DB_PATH", db)
    monkeypatch.setattr(v2, "READY_MARKER_DIR", db)
    monkeypatch.setattr(v2, "HASH_CACHE_PATH", tmp_path / "hashes.json")
    monkeypatch.setattr(v2, "ERROR_LOG_PATH", tmp_path / "errors.json")
    monkeypatch.setattr(v2, "PROFILE", "v2")

    def write(name, body):
        (vault / "Clinical" / f"{name}.md").write_text(body, encoding="utf-8")

    def run(incremental):
        v2._index_vault_v2(_DocEmb(), incremental, None)
        return lancedb.connect(str(db)).open_table(v2.VCHUNKS_TABLE)

    return write, run, db


NOTE_A = "# 坐骨神經痛\n\n坐骨神經痛的鑑別診斷包含椎間盤突出與梨狀肌症候群。\n"
NOTE_B = "# 腕隧道\n\n腕隧道症候群以正中神經傳導檢查確診。\n"


def _ng_hits(tbl, term):
    df = tbl.search(term, query_type="fts", fts_columns="text_ng").limit(10).to_pandas()
    return sorted(set(df["note"]))


def test_full_build_writes_text_ng_and_its_index(indexer_env):
    write, run, _ = indexer_env
    write("Sciatica", NOTE_A)
    tbl = run(incremental=False)
    assert "text_ng" in tbl.schema.names
    df = tbl.to_pandas()
    assert (df["text_ng"] == df["text"]).all()
    assert v2.ngram_index_present(tbl)
    assert _ng_hits(tbl, "神經") == ["Sciatica"]


def test_incremental_run_keeps_text_ng_current(indexer_env):
    write, run, _ = indexer_env
    write("Sciatica", NOTE_A)
    run(incremental=False)
    write("CTS", NOTE_B)
    tbl = run(incremental=True)
    assert _ng_hits(tbl, "神經") == ["CTS", "Sciatica"]
    assert _ng_hits(tbl, "腕隧") == ["CTS"]
    assert tbl.index_stats("text_ng_idx").num_unindexed_rows == 0


def _old_schema_table(db):
    """A vault_chunks_v2 as 3.4.x built it: no text_ng column."""
    fields = [f for f in v2.VCHUNKS_SCHEMA if f.name != "text_ng"]
    return lancedb.connect(str(db)).create_table(v2.VCHUNKS_TABLE, schema=pa.schema(fields))


def test_incremental_run_on_a_pre_350_table_still_writes(indexer_env, capsys):
    write, run, db = indexer_env
    _old_schema_table(db)
    write("Sciatica", NOTE_A)
    tbl = run(incremental=True)
    out = capsys.readouterr().out
    assert "text_ng" not in tbl.schema.names
    assert set(tbl.to_pandas()["note"]) == {"Sciatica"}
    assert "--migrate-ngram" in out


def test_migrate_ngram_upgrades_in_place_and_is_rerunnable(indexer_env):
    write, run, db = indexer_env
    _old_schema_table(db)
    write("Sciatica", NOTE_A)
    before = run(incremental=True).to_pandas()
    assert v2.migrate_ngram(db) == 0
    tbl = lancedb.connect(str(db)).open_table(v2.VCHUNKS_TABLE)
    df = tbl.to_pandas()
    assert (df["text_ng"] == df["text"]).all()
    assert [list(v) for v in df["vector"]] == [list(v) for v in before["vector"]]
    assert _ng_hits(tbl, "神經") == ["Sciatica"]
    assert v2.migrate_ngram(db) == 0          # second run: column kept, index rebuilt
    # ... and the next incremental run fills the column for new rows
    write("CTS", NOTE_B)
    tbl = run(incremental=True)
    assert _ng_hits(tbl, "腕隧") == ["CTS"]


def test_migrate_ngram_on_a_db_without_the_table(tmp_path):
    assert v2.migrate_ngram(tmp_path) == 1


def test_text_ng_is_not_in_the_indexing_signature():
    """Adding the column must not force a re-embed of an existing index."""
    assert not any("text_ng" in p or "ngram" in p for p in v2._signature_parts())


# --- /api/search and the chat context ----------------------------------------------

def test_api_search_follows_the_retrieval_setting(monkeypatch):
    import api_server
    monkeypatch.setattr(api_server, "_get_graph", lambda: {})
    monkeypatch.setattr(api_server, "vault_v2_active", lambda: True)
    with _search_env():
        monkeypatch.setattr(api_server, "VAULT_RETRIEVAL", "vector")
        vec = api_server.search(query="神經", n_results=3, folder=None)
        monkeypatch.setattr(api_server, "VAULT_RETRIEVAL", "hybrid")
        hyb = api_server.search(query="神經", n_results=3, folder=None)
    assert [r["note"] for r in vec["results"]] == ["Close", "Middle", "Exact"]
    assert hyb["results"][0]["note"] == "Exact"
    exact = hyb["results"][0]
    assert 0.1 < exact["similarity"] < 0.3   # weighted cosine (0.2 raw), not RRF (~0.03)
    assert exact.get("fts_rank") == 1                    # what the plugin groups on
    for res in (vec, hyb):
        assert not any(k.startswith("_") for r in res["results"] for k in r)


def test_chat_sections_override(monkeypatch):
    import api_server
    seen = []

    def fake_raw(args, ctx=None):
        seen.append(dict(args))
        return {"results": []}

    monkeypatch.setattr(api_server, "_vault_search_raw", fake_raw)
    quotas = {"vault": 3}
    monkeypatch.setattr(api_server, "CHAT_VAULT_SECTIONS_PER_NOTE", 0)
    api_server.chat_retrieve("q", quotas)
    monkeypatch.setattr(api_server, "CHAT_VAULT_SECTIONS_PER_NOTE", 3)
    api_server.chat_retrieve("q", quotas)
    assert "sections_per_note" not in seen[0]           # unset: vault_search's own setting
    assert seen[1]["sections_per_note"] == 3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
