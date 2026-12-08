"""
Vault Semantic Search MCP Server
Provides semantic search over the Obsidian vault via LanceDB + Ollama embeddings.

Tools:
  - vault_search: Semantic search across all vault notes
  - vault_similar: Find notes similar to a given note
  - vault_stats: Show index statistics

Run as: python mcp_server.py
Register: claude mcp add vault-search -- python "/abs/path/to/server/mcp_server.py"
"""

import os

# numpy ships its own OpenBLAS, which pre-commits one thread scratch buffer per CPU
# core the moment numpy is imported: 373 MB of private bytes uncapped versus 19 MB
# capped, measured on a 12-thread machine with numpy 2.5.1. This process runs no
# linear algebra of its own — embeddings come from Ollama, vector math from LanceDB
# — so cap it before anything below pulls numpy in. Export your own value to override.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import logging
import logging.handlers
import sys
import time
import traceback
from pathlib import Path

import lancedb
import ollama

from scoring import rerank
from indexer import open_db, TABLE_NAME, EMBEDDING_MODEL, OLLAMA_HOST, QUERY_PREFIX, _escape_sql
from graph_builder import load_graph, get_neighbors
from ppr import personalized_pagerank, related_notes

# Textbook index constants. The vault v1 index uses its own model (bge-m3);
# vault v2 uses the qwen3-family model imported further below.
from config import TEXTBOOK_EMBEDDING_MODEL
from parent_child import (
    TEXTBOOK_QUERY_PREFIX,
    QUERY_TEMPLATE_VERSION,
    CHUNKING_VERSION,
    CHUNKS_TABLE,
    PARENTS_TABLE,
    OLLAMA_NUM_CTX,
    CHILD_TARGET_TOKENS,
    CHILD_OVERLAP_TOKENS,
    get_tokenizer,
    tok_len,
)

# Vault v2 (parent-child chunking) — dual-track retrieval. The flag FILE decides
# which index vault_search reads; absent flag = legacy v1 (`vault` table).
# Toggle with `touch $VAULT_SEARCH_DATA_DIR/vault_v2.enabled` — no restart needed.
from vault_indexer import (
    VCHUNKS_TABLE,
    VPARENTS_TABLE,
    VAULT_QUERY_TEMPLATE_VERSION,
    EMBEDDING_MODEL as VAULT_V2_MODEL,
)

# Lazy-loaded graph
_graph_cache = None

# Parent lookup (textbook v2) - on-demand, NOT a resident cache.
# Holding every parent in a dict cost 2,120 MB of private bytes on a 162k-parent
# corpus; one `parent_id IN (...)` query for the ~20 parents a search really
# returns costs ~13 ms warm and leaves the process near 115 MB. Reading per query
# also removes the mtime + READY-marker reload dance: a search always sees the
# current index, with no stale window after a reindex.
PARENT_CACHE_COLUMNS = [
    "parent_id", "text", "file", "book", "chapter",
    "section_path", "section_path_raw", "page_start", "page_end",
    "token_count", "heading_origin", "figure_ids", "has_figure_ref",
    "chunking_version",
]

# Search-side parameters
MAX_PARENT_RETURN_TOKENS = 800
ABSOLUTE_PARENT_MAX_RETURN_TOKENS = 4000
MAX_TOTAL_PARENT_RETURN_TOKENS = 12000
MAX_CHILDREN_PER_PARENT = 2
SOFT_BOOK_DIVERSITY_THRESHOLD = 0.5  # apply max_per_book only if >50% from one book
DEFAULT_MAX_PER_BOOK = 3

# Cowork exclusion patterns — substrings marking DERIVATIVE notes (drafts, shared
# co-notes, scratch material) that should be filtered out of search by default.
# Configure via VAULT_SEARCH_EXCLUDE_PATTERNS. Empty by default.
from config import (
    COWORK_PATTERNS, SEARCH_LOG_PATH,
    VAULT_V2_FLAG, VAULT_QUERY_PREFIX, VAULT_SEARCH_LOG_PATH,
    SCOPE_MAP_PATH, DEFAULT_SCOPE_ENV,
    LECTURE_DB_PATH, LECTURE_SEARCH_LOG_PATH, BOOKS_META_PATH,
    TEXTBOOK_RETRIEVAL, TEXTBOOK_TABLE_SUFFIX,
    TEXTBOOK_RERANK, RERANK_POOL, RERANK_MAX_LENGTH, TEXTBOOK_DB_PATH,
    RERANK_GUIDELINE_PRIOR, RERANK_YEAR_PRIOR, VAULT_EXCERPT_CHARS,
    VAULT_RETRIEVAL, VAULT_FTS_COLUMN, VAULT_SECTIONS_PER_NOTE,
    VAULT_NGRAM_COLUMN, VAULT_PATH, NO_VAULT_MESSAGE,
    BROAD_REWRITE_CMD, BROAD_REWRITE_N, BROAD_REWRITE_TIMEOUT,
    FULL_RESULTS, SHORT_EXCERPT_CHARS,
    GRADE_CMD, GRADE_KEEP, GRADE_DEPTH, GRADE_TIMEOUT, GRADE_SKIP,
)
import scope as S
import books_meta
import provenance as PV
import table_units as TU
import lecture_meta
import reranker as RR
import broad_search as BS
import lexical_sweep as LX

def _is_cowork_path(s: str) -> bool:
    """Check if a book name, folder, or file path matches cowork exclusion patterns."""
    if not s:
        return False
    s_lower = s.lower()
    for pat in COWORK_PATTERNS:
        if pat.lower() in s_lower:
            return True
    return False

# Retrieval observability log (thread-safe via RotatingFileHandler)
_search_log_path = SEARCH_LOG_PATH
_search_log_path.parent.mkdir(parents=True, exist_ok=True)
_search_logger = logging.getLogger("textbook_search")
_search_logger.setLevel(logging.INFO)
if not _search_logger.handlers:
    _h = logging.handlers.RotatingFileHandler(
        str(_search_log_path), maxBytes=50 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    _h.setFormatter(logging.Formatter("%(message)s"))
    _search_logger.addHandler(_h)
    _search_logger.propagate = False

# Vault search observability log — records BOTH the v1 and v2 paths with the
# index_version that served each query, so a v1/v2 comparison has evidence from
# the first search rather than only after you decide to look.
_vault_log_path = VAULT_SEARCH_LOG_PATH
_vault_log_path.parent.mkdir(parents=True, exist_ok=True)
_vault_logger = logging.getLogger("vault_search")
_vault_logger.setLevel(logging.INFO)
if not _vault_logger.handlers:
    _vh = logging.handlers.RotatingFileHandler(
        str(_vault_log_path), maxBytes=50 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    _vh.setFormatter(logging.Formatter("%(message)s"))
    _vault_logger.addHandler(_vh)
    _vault_logger.propagate = False

_lecture_logger = logging.getLogger("lecture_search")
_lecture_logger.setLevel(logging.INFO)
if not _lecture_logger.handlers:
    LECTURE_SEARCH_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _lh = logging.handlers.RotatingFileHandler(
        str(LECTURE_SEARCH_LOG_PATH), maxBytes=50 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    _lh.setFormatter(logging.Formatter("%(message)s"))
    _lecture_logger.addHandler(_lh)
    _lecture_logger.propagate = False


def _log(logger, entry: dict, ctx: dict | None) -> None:
    """Write one observability line. Adds who asked (caller, session_id) and
    marks a zero-result search as a warning so it stands out when grepping."""
    ctx = ctx or {}
    entry["caller"] = ctx.get("caller") or "mcp"
    entry["session_id"] = ctx.get("session_id")
    n = entry.get("n_returned")
    entry["level"] = "warn" if n == 0 else "info"
    if n == 0:
        entry["warn"] = "zero_results"
    try:
        logger.info(_safe_json_dumps(entry))
    except Exception:
        pass  # never let logging break search


def find_relations_for_notes(graph_relations: list[dict], note_names: set[str]) -> list[dict]:
    """Find extracted relations where source_note is in the result set.

    Returns compact relation dicts: {from, to, type, source_note}.
    Limits to 15 relations to avoid output bloat.
    """
    if not graph_relations:
        return []
    matched = []
    for rel in graph_relations:
        if rel.get("source_note") in note_names:
            matched.append({
                "from": rel.get("from", ""),
                "to": rel.get("to", ""),
                "type": rel.get("type", ""),
                "source_note": rel.get("source_note", ""),
            })
    return matched[:15]


def find_entities_for_notes(graph_entities: dict, note_names) -> list[dict]:
    """Find extracted entities for result notes, in the order given.

    Returns compact list: [{note, entities: [{name, type, canonical}]}].
    Limits to 15 entries to avoid output bloat.

    `note_names` must be an ORDERED sequence. Passing a set made the block's
    order depend on PYTHONHASHSEED, so two servers on the same index answered
    the same query with the entity list shuffled — and the 15-entry cap then
    kept a different subset on each. Result rank is the order that means
    something, so callers pass the results in rank order.
    """
    if not graph_entities:
        return []
    matched = []
    for note in note_names:
        ents = graph_entities.get(note, [])
        if ents:
            matched.append({"note": note, "entities": ents[:10]})
    return matched[:15]


def get_graph():
    global _graph_cache
    if _graph_cache is None:
        _graph_cache = load_graph()
    return _graph_cache


def get_table():
    db = open_db()
    return db.open_table(TABLE_NAME)


def get_textbook_chunks_table():
    db = open_textbook_db()
    if CHUNKS_TABLE not in db.table_names():
        return None
    return db.open_table(CHUNKS_TABLE)


def get_textbook_parents_table():
    db = open_textbook_db()
    if PARENTS_TABLE not in db.table_names():
        return None
    return db.open_table(PARENTS_TABLE)


# --- Lecture corpus: a second textbook-format DB, opened by path -------------

def lecture_enabled() -> bool:
    return bool(LECTURE_DB_PATH) and LECTURE_DB_PATH.exists()


def open_textbook_db():
    """The database holding the textbook tables (VAULT_SEARCH_TEXTBOOK_DB_PATH,
    default the vault's DB_PATH)."""
    return lancedb.connect(str(TEXTBOOK_DB_PATH))


def _lecture_db():
    return lancedb.connect(str(LECTURE_DB_PATH))


def get_corpus_tables(corpus: str):
    """(chunks, parents) for 'textbook' or 'lecture'; (None, None) when absent.

    The textbook tables carry VAULT_SEARCH_TEXTBOOK_TABLE_SUFFIX when the index
    was built with a non-default model (textbook_indexer.py --model)."""
    suffix = ""
    if corpus == "lecture":
        if not lecture_enabled():
            return None, None
        db = _lecture_db()
    else:
        db = open_textbook_db()
        suffix = TEXTBOOK_TABLE_SUFFIX
    names = db.table_names()
    cn, pn = CHUNKS_TABLE + suffix, PARENTS_TABLE + suffix
    chunks = db.open_table(cn) if cn in names else None
    parents = db.open_table(pn) if pn in names else None
    return chunks, parents


# IN-list size per query. LanceDB scans the parents table for this filter, so one
# round trip per search is the win; splitting huge id lists keeps the SQL bounded.
PARENT_FETCH_BATCH = 200


def fetch_parents_by_id(table, parent_ids, columns) -> dict[str, dict]:
    """Read just the named parents, keyed by parent_id. Empty dict on any miss."""
    if table is None:
        return {}
    uniq = list(dict.fromkeys(pid for pid in parent_ids if pid))
    if not uniq:
        return {}
    out: dict[str, dict] = {}
    for i in range(0, len(uniq), PARENT_FETCH_BATCH):
        batch = uniq[i:i + PARENT_FETCH_BATCH]
        quoted = ",".join("'" + _escape_sql(pid) + "'" for pid in batch)
        df = (
            table.search()
            .where(f"parent_id IN ({quoted})")
            .select(columns)
            .limit(len(batch))
            .to_pandas()
        )
        for _, row in df.iterrows():
            out[row["parent_id"]] = row.to_dict()
    return out


def fetch_textbook_parents(parent_ids) -> dict[str, dict]:
    """Read the textbook parents a search actually returns. Metadata columns only -
    pulling the vector column here would multiply the transfer for no gain."""
    return fetch_parents_by_id(
        get_textbook_parents_table(), parent_ids, PARENT_CACHE_COLUMNS
    )


# --- Vault v2 tables --------------------------------------------------------

VAULT_PARENT_CACHE_COLUMNS = ["parent_id", "text", "token_count"]


def vault_v2_active() -> bool:
    """True when the v2 index should serve vault searches (flag file present)."""
    return bool(VAULT_V2_FLAG) and VAULT_V2_FLAG.exists()


def get_vault_chunks_table():
    db = open_db()
    if VCHUNKS_TABLE not in db.table_names():
        return None
    return db.open_table(VCHUNKS_TABLE)


def fetch_vault_parents(parent_ids) -> dict[str, dict]:
    """Read the v2 vault parents a search returns — same on-demand rule as the
    textbook side above: never hold the whole parent table in memory."""
    db = open_db()
    if VPARENTS_TABLE not in db.table_names():
        return {}
    return fetch_parents_by_id(
        db.open_table(VPARENTS_TABLE), parent_ids, VAULT_PARENT_CACHE_COLUMNS
    )


def _truncate_text_to_tokens(text: str, max_tokens: int) -> tuple[str, bool, int]:
    """Truncate text at sentence boundary within max_tokens. Returns (text, was_truncated, tokens_returned)."""
    tokenizer = get_tokenizer()
    full_tokens = tok_len(text)
    if full_tokens <= max_tokens:
        return (text, False, full_tokens)
    # Token-based truncation: encode + decode at limit
    ids = tokenizer.encode(text, add_special_tokens=False)
    truncated_ids = ids[:max_tokens]
    truncated = tokenizer.decode(truncated_ids, skip_special_tokens=True)
    # Snap to last sentence boundary if reasonable
    for sep in ["。", "！", "？", ".", "!", "?", "\n\n", "\n"]:
        idx = truncated.rfind(sep)
        if idx > len(truncated) * 0.7:  # only snap if we don't lose too much
            truncated = truncated[: idx + len(sep)]
            break
    return (truncated, True, max_tokens)


def get_ollama():
    return ollama.Client(host=OLLAMA_HOST)


def embed_query(text: str) -> list[float]:
    """Embed a search query with instruction prefix."""
    client = get_ollama()
    response = client.embed(model=EMBEDDING_MODEL, input=[QUERY_PREFIX + text])
    return response["embeddings"][0]


def _clean(text: str) -> str:
    """Remove surrogate characters that break JSON serialization on Windows."""
    if not isinstance(text, str):
        return str(text)
    return text.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")


def _safe_json_dumps(obj, **kwargs) -> str:
    """json.dumps that guarantees no surrogate characters in output."""
    raw = json.dumps(obj, ensure_ascii=False, **kwargs)
    return _clean(raw)


def _cosine_for_notes(table, query_embedding, notes: list[str]) -> dict[str, float]:
    """Best cosine similarity per note, for notes outside the top-N vector hits.

    Graph candidates reach vault_similar through the wiki-link graph, not through
    the vector search, so they arrive carrying no similarity at all. Every row
    reports a real cosine, so fetch theirs with one prefiltered vector query. It
    is a cosine, not a relevance score: graph-only notes usually score low on it,
    and their rows say `retrieved_by: ["graph"]`.
    """
    if not notes:
        return {}
    quoted = ", ".join("'" + _escape_sql(n) + "'" for n in notes)
    try:
        df = (table.search(query_embedding).metric("cosine")
              .where(f"note IN ({quoted})", prefilter=True)
              .limit(min(len(notes) * 20, 2000)).to_pandas())
    except Exception:
        # Older lancedb without prefilter support: better a missing number than
        # a broken tool call. These notes fall back to 0.0 at the call site.
        return {}
    best: dict[str, float] = {}
    for _, row in df.iterrows():
        note = _clean(str(row.get("note", "")))
        sim = round(max(0.0, 1 - float(row.get("_distance", 0))), 4)
        if sim > best.get(note, -1.0):
            best[note] = sim
    return best


# Characters of v1 chunk text returned as an excerpt (format_results: the v1
# vault_search fallback and vault_similar). The v2 path quotes the whole matched
# section instead — see VAULT_EXCERPT_CHARS in config.py.
EXCERPT_CHARS = 800


def format_results(results_df, include_excerpt: bool = False) -> list[dict]:
    """Format LanceDB DataFrame results into readable output.

    Reads the section from whichever column the table has: v1 stores one heading
    in `section`, v2 stores the full heading path in `section_path`.
    """
    formatted = []
    for pos, (_, row) in enumerate(results_df.iterrows(), 1):
        entry = {
            "file": _clean(str(row.get("file", ""))),
            "note": _clean(str(row.get("note", ""))),
            "section": _clean(str(row.get("section", "") or row.get("section_path", ""))),
            "folder": _clean(str(row.get("folder", ""))),
            "tags": _clean(str(row.get("tags", ""))),
            "similarity": round(max(0, 1 - float(row.get("_distance", 0))), 4) if "_distance" in row.index else None,
            "mtime": float(row["mtime"]) if row.get("mtime") is not None else None,
        }
        if "_distance" in row.index:   # a vector search; its rows come in rank order
            entry.update(leg_fields(vector_rank=pos))
        if include_excerpt:
            text = str(row.get("text", ""))
            entry["excerpt"] = _clean(text[:EXCERPT_CHARS]) if text else ""
        formatted.append(entry)
    return formatted


# --- Compact Markdown output (token-efficient; replaces raw nested JSON) ---
# Tool results fed to the model as raw indent=2 JSON spend ~50-60% of tokens on
# braces, quotes, key names, and duplicate/internal fields. Markdown drops that
# overhead with zero loss of the information the model actually uses. The
# observability JSON still goes to the .jsonl search log.

def _fmt_sim(s) -> str:
    return f"{s:.2f}" if isinstance(s, (int, float)) else "?"


def format_vault_markdown(results: list[dict], query: str, *,
                          include_excerpt: bool = False,
                          graph_linked: list[str] | None = None,
                          entities: list[dict] | None = None,
                          relations: list[dict] | None = None,
                          header: str = "vault_search",
                          full_results: int | None = None, excerpt_chars: int = 300) -> str:
    """Render vault_search / vault_similar results as compact Markdown. With `full_results`
    = k > 0 only the first k excerpts are whole sections, the rest are cut at `excerpt_chars`."""
    if not results:
        return f'No vault notes found for "{query}".'
    lines = [f'# {header}: "{query}" — {len(results)} notes', ""]
    if _found_off_vector(results):
        lines[1:1] = [SIM_LEGEND]
    n_short = 0
    for i, r in enumerate(results, 1):
        meta = []
        sec = r.get("section", "")
        if sec:
            meta.append(sec)
        folder = r.get("folder", "")
        if folder:
            meta.append(folder)
        meta.append(f"sim {_fmt_sim(r.get('similarity'))}")
        via = via_token(r)
        if via:
            meta.append(via)
        lines.append(f"{i}. [[{r.get('note','')}]] · " + " · ".join(meta))
        tags = r.get("tags", "")
        if tags and tags not in ("", "[]", "nan"):
            lines.append(f"   tags: {tags}")
        if include_excerpt and r.get("excerpt"):
            ex = r["excerpt"]
            if full_results and full_results > 0 and i > full_results:
                short = BS.hit_excerpt(ex, r.get("hit", ""), excerpt_chars)
                if len(short) < len(ex):
                    ex = short
                    n_short += 1
            lines.append(f"   {ex}")
    if n_short:
        lines += ["", f"> notes {full_results + 1}-{len(results)} show part of the section, from the match: "
                      f"open the note for the rest."]
    if graph_linked:
        lines += ["", "graph-linked: " + ", ".join(f"[[{n}]]" for n in graph_linked)]
    if entities:
        lines += ["", "entities:"]
        for e in entities:
            parts = []
            for x in e.get("entities", []):
                nm = " ".join(str(x.get("name", "")).split())[:40]
                if nm:
                    parts.append(f"{nm}({x.get('type','')})")
            if parts:
                lines.append(f"- [[{e.get('note','')}]]: {', '.join(parts)}")
    if relations:
        rel_str = ", ".join(
            f"{r.get('from','')} —{r.get('type','')}→ {r.get('to','')}" for r in relations
        )
        lines += ["", "relations: " + rel_str]
    return "\n".join(lines)


def format_related_markdown(related: list[dict], note: str) -> str:
    """Render vault_related results as compact Markdown."""
    if not related:
        return f'No graph-related notes found for "{note}".'
    lines = [f'# vault_related: [[{note}]] — {len(related)} related', ""]
    for i, r in enumerate(related, 1):
        meta = [m for m in (r.get("folder", ""),) if m]
        meta.append(f"score {_fmt_sim(r.get('score'))}")
        lines.append(f"{i}. [[{r.get('note','')}]] · " + " · ".join(meta))
    return "\n".join(lines)


_CORPUS_ROOT_CACHE: dict = {}


def textbook_corpus_root(db_path=None) -> str:
    """The corpus a v3 textbook DB was built from (``_v3_state/index_meta*.json`` → ``corpus``),
    so callers know what each result's relative ``file`` path is relative to. ``""`` for a
    v2 DB (no state dir) or unreadable meta. Cached per DB path."""
    db = Path(db_path or TEXTBOOK_DB_PATH)
    key = str(db)
    if key not in _CORPUS_ROOT_CACHE:
        root = ""
        st = db / "_v3_state"
        for meta in ([st / "index_meta.json"] + sorted(st.glob("index_meta__*.json"))) if st.is_dir() else []:
            try:
                root = json.loads(meta.read_text(encoding="utf-8")).get("corpus", "") or ""
            except (OSError, ValueError):
                continue
            if root:
                break
        _CORPUS_ROOT_CACHE[key] = root
    return _CORPUS_ROOT_CACHE[key]


def short_excerpt(r: dict, n: int) -> str:
    """`n` characters of a result's section, starting one line above the passage the search
    matched (the child chunk), not at the head of the section."""
    hit = _strip_heading_prefix(str(r.get("text") or ""))
    return BS.hit_excerpt(str(r.get("parent_text") or r.get("text") or ""), hit, n)


def format_textbook_markdown(results: list[dict], query: str, header: str = "textbook_search",
                             full_results: int | None = None, excerpt_chars: int = 300) -> str:
    """Render textbook_search / lecture_search results as compact Markdown.

    Drops internal/duplicate fields (parent_id, section==section_path,
    page==page_start, parent_truncated, *_tokens, chunk_*, n_siblings,
    heading_origin, and the child `text` excerpt already contained in parent_text).
    With `full_results` = k > 0 only the first k results carry their whole section;
    the others carry an `excerpt_chars` excerpt that starts at the match (a table
    unit always comes whole: a row without its header is not citable)."""
    if not results:
        what = "lecture" if header == "lecture_search" else "textbook"
        return f'No {what} passages found for "{query}".'
    lines = [f'# {header}: "{query}" — {len(results)} passages', ""]
    root = textbook_corpus_root() if header == "textbook_search" else ""
    if root:
        lines[1:1] = [f"files are relative to `{root}`"]
    if _found_off_vector(results):
        lines[1:1] = [SIM_LEGEND]
    n_short = 0
    for i, r in enumerate(results, 1):
        # Printed page first, then the PDF page (eval/boundary_check.py tests this rendering).
        loc = PV.cite_location(r)
        loc.append(f"sim {_fmt_sim(r.get('similarity'))}")
        via = via_token(r)
        if via:
            loc.append(via)
        if r.get("rank_before_rerank"):
            # The rank change, not the raw logit: a cross-encoder score is not
            # comparable across queries and must not read as a threshold.
            loc.append(f"reranked from #{r['rank_before_rerank']}")
        sec = r.get("section") or r.get("section_path") or ""
        head = f"{i}. **{r.get('book','')}**"
        if sec:
            head += f" · {sec}"
        head += " · " + " · ".join(loc)
        lines.append(head)
        lines.append(f"   ({r.get('file','')})")
        prov = books_meta.describe(r.get("meta") or {}) or lecture_meta.describe(r)
        if prov:
            lines.append(f"   source: {prov}")
        flag = r.get("table_review_flag")
        if flag == TU.REVIEW:
            lines.append("   ⚠️ table needs checking against the PDF page before any value is cited")
        elif flag == TU.UNVERIFIED:
            lines.append("   ⚠️ table structure unverified")
        ptext = r.get("parent_text") or r.get("text") or ""
        if ptext and full_results and full_results > 0 and i > full_results and not r.get("table_id"):
            short = short_excerpt(r, excerpt_chars)
            if len(short) < len(ptext):
                ptext = short
                n_short += 1
        if ptext:
            lines.append(ptext)
        if r.get("has_figure_ref") and r.get("figure_ids"):
            lines.append(f"   figures: {', '.join(r['figure_ids'])}")
        lines.append("")
    if n_short:
        lines.append(f"> results {full_results + 1}-{len(results)} show a short excerpt from the match: "
                     f"call again with full_parent=true, or open the file, for the whole section.")
    note = _precedence_note(results) if header == "textbook_search" else ""
    if note:
        lines.append(note)
    return "\n".join(lines).rstrip()


def _precedence_note(results: list[dict]) -> str:
    """A one-line reminder when a guideline sits next to an OLDER textbook edition -- the case
    where answers followed the textbook against the guideline (Phase 0 e2e, T3)."""
    def year(r):
        y = (r.get("meta") or {}).get("year") or r.get("year")
        try:
            return int(y)
        except (TypeError, ValueError):
            return None

    def ctype(r):
        return (r.get("meta") or {}).get("corpus_type") or r.get("corpus_type") or ""

    g_years = [y for r in results if ctype(r) == "guideline" and (y := year(r))]
    t_years = [y for r in results if ctype(r) != "guideline" and (y := year(r))]
    if not g_years or not t_years or min(t_years) >= max(g_years):
        return ""
    return (f"> precedence: guideline passages ({max(g_years)}) appear with older textbook editions "
            f"(from {min(t_years)}). If they disagree, the newer guideline takes precedence over the "
            f"older textbook; say so and cite both.")


# --- MCP Protocol ---

TOOLS = [
    {
        "name": "vault_search",
        "description": "Semantic search across the Obsidian vault. Returns the most relevant note chunks for a natural language query. Supports Chinese, English, and mixed queries. Use this to find notes related to a topic, symptom, condition, or concept.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query (Chinese, English, or mixed). E.g. '脊髓損傷的膀胱管理' or 'stroke rehabilitation upper limb'"
                },
                "n_results": {
                    "type": "integer",
                    "description": "Number of results to return (default: 10, max: 30)",
                    "default": 10
                },
                "scope": {
                    "type": "string",
                    "description": "Optional: which part of the vault to search — a scope name from the server's scope map, 'personal' (folders not in any scope) or 'all'. Omit to use the server's default scope."
                },
                "folder": {
                    "type": "string",
                    "description": "Optional: filter to a specific top-level folder of your vault"
                },
                "include_excerpt": {
                    "type": "boolean",
                    "description": "Include the matched section's text in results (default: false). The first 3 notes carry the whole section the hit belongs to, the others the start of it. Set true when you need content for summarization.",
                    "default": False
                },
                "include_graph_details": {
                    "type": "boolean",
                    "description": "Also list the entities and relations extracted from the result notes (default: false; long and noisy).",
                    "default": False
                },
                "boost_recent": {
                    "type": "boolean",
                    "description": "Apply recency weighting — recently modified notes score higher (default: true)",
                    "default": True
                },
                "include_archived": {
                    "type": "boolean",
                    "description": "When false (default), notes in the configured archive folder are deprioritized. Set true to treat archived notes equally.",
                    "default": False
                },
                "exclude_cowork": {
                    "type": "boolean",
                    "description": "When true (default), filter out derivative notes matching the configured exclude patterns (e.g. drafts, shared co-notes, scratch material). Set false only if you explicitly need to include them (rare — e.g., for cleanup). No-op when no exclude patterns are configured.",
                    "default": True
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "vault_related",
        "description": "Find notes RELATED to a given note via the wiki-link graph (personalized PageRank / LinearRAG-style propagation). Unlike vault_search (semantic), this seeds from a note's own links and surfaces multi-hop connected notes — including ones that share no text but are conceptually linked. Use to discover related notes, expand context around a note, or suggest links. Give the note's title (filename without .md).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "note": {
                    "type": "string",
                    "description": "The note title (filename without .md) to find related notes for. E.g. 'Achilles tendinopathy' or 'CVA'."
                },
                "n_results": {
                    "type": "integer",
                    "description": "Number of related notes to return (default: 12, max: 30)",
                    "default": 12
                },
                "scope": {
                    "type": "string",
                    "description": "Optional: which part of the vault to search — a scope name from the server's scope map, 'personal' (folders not in any scope) or 'all'. Omit to use the server's default scope."
                }
            },
            "required": ["note"]
        }
    },
    {
        "name": "vault_similar",
        "description": "Find notes similar to a given note. Provide a note filename (without .md) to find semantically related notes in the vault.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "note_name": {
                    "type": "string",
                    "description": "The note name (without .md extension) to find similar notes for"
                },
                "n_results": {
                    "type": "integer",
                    "description": "Number of similar notes to return (default: 10)",
                    "default": 10
                },
                "scope": {
                    "type": "string",
                    "description": "Optional: which part of the vault to search — a scope name from the server's scope map, 'personal' (folders not in any scope) or 'all'. Omit to use the server's default scope."
                }
            },
            "required": ["note_name"]
        }
    },
    {
        "name": "vault_stats",
        "description": "Show statistics about the vault semantic index: total chunks, files indexed, etc.",
        "inputSchema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "textbook_search",
        "description": "Semantic search across an optional secondary corpus of long-form reference documents (e.g. converted textbooks / manuals), indexed separately from your notes. Parent-child two-tier index — children for the precise hit, parent_text for the surrounding subsection context. The first 3 results carry their subsection, the rest a short excerpt from the match (each with its file and page, so you can open it). Set full_parent=true to retrieve untruncated parent text for every result (capped at 4K tokens per parent and 12K total). Each passage carries its provenance (`source:` type, edition, year). When passages disagree: the newer edition of the same work wins; a guideline whose year is not older than a textbook edition takes precedence over that textbook; a single study never overrides a guideline or textbook consensus. State the disagreement and cite both sides instead of silently picking one.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query (Chinese, English, or mixed)"
                },
                "n_results": {
                    "type": "integer",
                    "description": "Number of results (default: 10, max: 50). 10 is usually sufficient — avoid 20+ to save tokens.",
                    "default": 10
                },
                "book": {
                    "type": "string",
                    "description": "Optional: filter by source/book folder name within the reference corpus"
                },
                "full_parent": {
                    "type": "boolean",
                    "description": "If true, return untruncated parent_text (per-parent cap 4K tokens, total budget 12K). Default false (parent_text truncated to 800 tokens).",
                    "default": False
                },
                "exclude_cowork": {
                    "type": "boolean",
                    "description": "When true (default), filter out derivative sources matching the configured exclude patterns. Set false only if you explicitly need to inspect them (rare — e.g., for cleanup or comparison). No-op when no exclude patterns are configured.",
                    "default": True
                },
                "corpus_type": {
                    "type": "string",
                    "description": "Optional: restrict to one source type from the book table, e.g. 'guideline' or 'textbook'. Use this to search guidelines, rather than guessing a book folder name."
                },
                "include_superseded": {
                    "type": "boolean",
                    "description": "When false (default), sources marked superseded or derivative in the book table are hidden. Set true to compare an old edition against its replacement.",
                    "default": False
                },
                "query_en": {
                    "type": "string",
                    "description": "Optional: the query rewritten in English with the exact drug names, units and abbreviations you expect the source to use. The reference corpus is English: keyword matching uses this instead of `query` when the server runs hybrid search. Give it for Chinese or mixed queries."
                }
            },
            "required": ["query"]
        }
    }
]

LECTURE_TOOL = {
    "name": "lecture_search",
    "description": "Semantic search across the lecture-notes corpus (talks and courses the user attended: what a specific speaker taught and how they do it). Separate index and separate ranking from textbook_search — use it for 'what did the lecture say' questions, and textbook_search for reference-text answers.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natural language search query (Chinese, English, or mixed)"},
            "n_results": {"type": "integer", "description": "Number of results (default: 10, max: 50)", "default": 10},
            "course": {"type": "string", "description": "Optional: restrict to one course folder"},
            "full_parent": {"type": "boolean", "description": "Return untruncated parent text (same caps as textbook_search)", "default": False}
        },
        "required": ["query"]
    }
}


if lecture_enabled():
    TOOLS.append(LECTURE_TOOL)

BROAD_TOOL = {
    "name": "broad_search",
    "description": (
        "Collect EVERYTHING relevant to one question in a single call: searches the textbooks, the lecture notes "
        "and the vault with every phrasing you give, fuses the rankings, re-scores the pool against your question "
        "with the local cross-encoder, and returns ONE list of passages (corpus, file, location, short excerpt). "
        "Use it first for 'list all / which / what are the criteria for ...' questions, instead of calling "
        "textbook_search, lecture_search and vault_search over and over. On every call, fill in both `queries` "
        "and `terms` yourself. `queries`: several different phrasings of the question (5-10 is good: English and "
        "Chinese wording, lay words and technical terms, synonyms, the underlying conditions, mechanisms, "
        "management). `terms`: the words a relevant passage would literally contain (synonyms, abbreviations, "
        "eponyms, English and Traditional Chinese terms), so every file is also scanned for them: that reaches "
        "passages semantic search ranks low. Only when you give no `queries` does the server fall back to writing "
        "the phrasings (and terms) itself with a Haiku rewrite, if a rewrite command is configured. A chapter or vault section is listed once, with an `also in "
        "this file` line; excerpts are short and start at the match, open the file for the full text. When the "
        "server grades lists (a `graded:` note at the end), passages a grader judged unrelated or only passing "
        "mentions are already removed: the list is meant to be read as is. When to call it (measured on one "
        "library): a small calling model (Haiku-class) should call it before reading files, even for a single "
        "fact; a larger model that can read the corpus files directly may grep them for a single fact instead "
        "(as accurate in that test), but should still start a 'list everything' question here: about the same breadth "
        "as repeated grepping, at a fraction of the cost and context."),
    "inputSchema": {
        "type": "object",
        "properties": {
            "question": {"type": "string",
                         "description": "The question as the user asked it. The final list is ranked against this text."},
            "queries": {"type": "array", "items": {"type": "string"},
                        "description": f"Fill in on every call: several different phrasings of the question, up to {BS.MAX_QUERIES} (Chinese, English, mixed). Each is searched in every corpus. Without it the server falls back to a Haiku rewrite."},
            "n_results": {"type": "integer", "default": BS.DEFAULT_N,
                          "description": f"Length of the returned list (default {BS.DEFAULT_N}, max {BS.MAX_N}). "
                                         "When the server grades the list, the top units are graded "
                                         "and only the relevant ones come back, so the list can be "
                                         "longer or shorter than this."},
            "corpora": {"type": "array", "items": {"type": "string", "enum": list(BS.CORPORA)},
                        "description": "Optional: search only these corpora. Default: all that exist."},
            "excerpt_chars": {"type": "integer", "default": BS.EXCERPT_CHARS,
                              "description": f"Excerpt length per passage (default {BS.EXCERPT_CHARS})."},
            "rewrite": {"type": "boolean",
                        "description": "When no `queries` are given: let the server write phrasings (default true if configured)."},
            "scope": {"type": "string", "description": "Optional: vault scope, as for vault_search."},
            "corpus_type": {"type": "string",
                            "description": "Optional: restrict the textbook part to one source type, e.g. 'guideline'."},
            "terms": {"type": "array", "items": {"type": "string"},
                      "description": (f"Fill in on every call: up to {LX.MAX_TERMS} words a relevant passage would literally contain "
                                      "(English terms, eponyms, abbreviations, synonyms, Traditional Chinese terms; 1-4 words "
                                      "each, specific, not 'treatment' or 'pain' alone). Every file that contains them is "
                                      "scanned for (case-insensitive, needs ripgrep on the server), the best "
                                      f"{LX.MAX_UNITS} files join the candidates. Reaches passages semantic search ranks low.")},
        },
        "required": ["question"],
    },
}
TOOLS.append(BROAD_TOOL)


# --- Which retrieval found a row -------------------------------------------------
# `similarity` is a cosine, and a row only the full-text side (or the link graph)
# found usually sits far from the query in vector space: its cosine is low by
# design. So every row also says which leg(s) found it and at what rank, as
# additive fields: `retrieved_by` (["vector"], ["fts"], ["vector", "fts"],
# ["graph"], ["vector", "graph"]) and `vector_rank` / `fts_rank` / `graph_rank`
# (1-based, on that leg's own list, only for the legs present).

_LEGS = ("vector", "fts", "graph")
_RRF_CLS = None


def _rrf_reranker():
    """LanceDB's RRF reranker, plus each row's rank on the vector and FTS legs.

    RRF scores a row from its position in each leg's list and returns only the
    fused score, so the ranks are recorded here from the same two lists, in the
    same order RRF reads them. Columns `_vector_rank` / `_fts_rank` (null when
    that leg did not return the row). If recording them fails the fused result
    comes back untouched: the rows then carry no `retrieved_by` rather than the
    search silently falling back to vector."""
    global _RRF_CLS
    if _RRF_CLS is None:
        import pyarrow as pa
        from lancedb.rerankers import RRFReranker

        def _ranks(tbl):
            if tbl is None or tbl.num_rows == 0 or "_rowid" not in tbl.column_names:
                return {}
            return {rid: i for i, rid in enumerate(tbl["_rowid"].to_pylist(), 1)}

        class _LegRankRRF(RRFReranker):
            def rerank_hybrid(self, query, vector_results, fts_results):
                out = super().rerank_hybrid(query, vector_results, fts_results)
                try:
                    vr, fr = _ranks(vector_results), _ranks(fts_results)
                    ids = out["_rowid"].to_pylist()
                    out = out.append_column(
                        "_vector_rank", pa.array([vr.get(i) for i in ids], type=pa.int32()))
                    out = out.append_column(
                        "_fts_rank", pa.array([fr.get(i) for i in ids], type=pa.int32()))
                except Exception:  # noqa: BLE001 -- labels are extra; never lose the search
                    pass
                return out

        _RRF_CLS = _LegRankRRF
    return _RRF_CLS()


def _rank_value(row, col):
    """An int rank from a result row, or None (missing, null, NaN)."""
    try:
        v = row.get(col)
    except Exception:  # noqa: BLE001
        return None
    try:
        if v is None or v != v:
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


def leg_fields(vector_rank=None, fts_rank=None, graph_rank=None) -> dict:
    """`retrieved_by` plus the rank of each leg that found the row; {} if none."""
    ranks = {"vector": vector_rank, "fts": fts_rank, "graph": graph_rank}
    legs = [leg for leg in _LEGS if ranks[leg] is not None]
    out: dict = {"retrieved_by": legs} if legs else {}
    for leg in legs:
        out[f"{leg}_rank"] = int(ranks[leg])
    return out


def _row_leg_fields(row, mode: str, position: int) -> dict:
    """Leg fields for one LanceDB result row. `position` is the row's 1-based
    place in a single-leg result list (vector or fts mode)."""
    if mode == "hybrid":
        return leg_fields(vector_rank=_rank_value(row, "_vector_rank"),
                          fts_rank=_rank_value(row, "_fts_rank"))
    if mode == "fts":
        return leg_fields(fts_rank=position)
    return leg_fields(vector_rank=position)


def via_token(r: dict) -> str:
    """'via vector #2 + fts #1' for a result row; '' when it carries no legs."""
    legs = r.get("retrieved_by") or []
    parts = []
    for leg in legs:
        rank = r.get(f"{leg}_rank")
        parts.append(f"{leg} #{rank}" if rank else str(leg))
    return ("via " + " + ".join(parts)) if parts else ""


def _found_off_vector(results: list[dict]) -> bool:
    return any(set(r.get("retrieved_by") or []) - {"vector"} for r in results)


# One line above a result list that has full-text or graph rows. Facts only:
# what the number is and why those rows score low on it.
SIM_LEGEND = ("sim comes from the vector cosine and is not a relevance score: rows found "
              "by full text only (via fts) or through the link graph (via graph) often "
              "score low on it.")


def _row_similarity(row, query_vec=None) -> float:
    """Cosine similarity of a result row to the query.

    Vector search gives it as 1 - `_distance`. Hybrid (RRF) and FTS rows carry
    no `_distance` -- RRF replaces it with `_relevance_score` -- so the cosine
    is computed from the row's own `vector` against the query vector (both
    L2-normalised, so the dot product is the cosine). 0.0 only when neither is
    available."""
    d = row.get("_distance")
    try:
        d = float(d)
    except (TypeError, ValueError):
        d = float("nan")
    if d == d:  # not NaN
        return round(max(0.0, 1.0 - d), 4)
    v = row.get("vector")
    if query_vec is None or v is None:
        return 0.0
    try:
        if len(v) != len(query_vec):
            return 0.0
        dot = sum(float(a) * float(b) for a, b in zip(v, query_vec))
    except (TypeError, ValueError):
        return 0.0
    if dot != dot:
        return 0.0
    return round(max(0.0, dot), 4)


# v3 index columns copied onto a result when the row has them (see
# textbook_indexer.py). A v2 index has none of them; nothing breaks.
V3_RESULT_FIELDS = (
    "source", "lineage", "chapter_id", "chapter_number", "section_kind",
    "pdf_page_start", "pdf_page_end", "printed_page_start", "printed_page_end",
    "page_confidence", "char_start", "char_end", "table_id", "table_review_flag",
    "edition", "year", "tier", "status", "corpus_type", "source_hash", "split_method",
)
_INT_FIELDS = {"chapter_number", "pdf_page_start", "pdf_page_end", "char_start", "char_end",
               "year", "tier"}


def _opt(row, key):
    """A row value, or None when the column is missing, null, NaN or ''."""
    try:
        v = row.get(key)
    except Exception:
        return None
    if v is None:
        return None
    try:
        if v != v:  # NaN
            return None
    except Exception:
        pass
    if isinstance(v, str):
        v = _clean(v)
        return v or None
    if key in _INT_FIELDS:
        try:
            return int(v)
        except (TypeError, ValueError):
            return None
    return v


def _index_meta_fallback(results: list[dict]) -> None:
    """books.json (query time) wins; columns written at index time fill gaps."""
    for r in results:
        m = r.setdefault("meta", {})
        for k in ("edition", "year", "tier", "corpus_type", "status"):
            if r.get(k) is not None and not m.get(k):
                m[k] = r[k]


def _strip_heading_prefix(text: str) -> str:
    """Drop the '[book — chapter > section]' line every stored child opens with."""
    if text.startswith("[") and "\n" in text:
        first, rest = text.split("\n", 1)
        if first.endswith("]"):
            return rest
    return text


def _table_flag_from_text(*texts: str) -> str | None:
    for t in texts:
        if t and TU.REVIEW_RE.search(t):
            return TU.REVIEW
    for t in texts:
        if t and TU.UNVERIFIED_RE.search(t):
            return TU.UNVERIFIED
    return None


def _provenance_fields(r: dict, parent_text: str) -> dict:
    """I6 fields for one textbook result. Omitted when unknown, so a consumer
    can tell "not recorded" from a value."""
    m = r.get("meta") or {}
    out = {}
    for k in ("source", "chapter_id", "chapter_number", "section_kind", "pdf_page_start",
              "pdf_page_end", "printed_page_start", "printed_page_end", "char_start",
              "char_end", "table_id", "source_hash", "split_method"):
        if r.get(k) is not None:
            out[k] = r[k]
    if r.get("id"):
        out["chunk_id"] = r["id"]
    # A v2 row's pages are physical PDF pages too, just not narrowed to the chunk.
    out["page_confidence"] = r.get("page_confidence") or PV.PDF_ONLY
    if "table_review_flag" in r:
        flag = r["table_review_flag"]
    else:
        # v2 index: the converter's flag comments are in the stored text.
        texts = [r.get("text", "")]
        if r.get("chunk_kind") in ("table", "table_fragment"):
            texts.append(parent_text)
        flag = _table_flag_from_text(*texts)
    if flag:
        out["table_review_flag"] = flag
    for k in ("tier", "year", "status", "corpus_type", "edition"):
        v = m.get(k) if m.get(k) not in (None, "") else r.get(k)
        if v not in (None, ""):
            out[k] = v
    return out


class TextbookIndexMissing(RuntimeError):
    """The textbook v2 index has not been built yet."""


def _textbook_search_v2(arguments: dict, ctx: dict | None = None, corpus: str = "textbook") -> str:
    """MCP entry point: run the v2 search and render it as compact Markdown.

    Thin wrapper over `_textbook_search_v2_raw()` so tests and benchmarks can
    consume structured results instead of parsing Markdown back into dicts.
    """
    try:
        results = _textbook_search_v2_raw(arguments, ctx=ctx, corpus=corpus)
    except TextbookIndexMissing as exc:
        return json.dumps({"error": str(exc)})
    header = "lecture_search" if corpus == "lecture" else "textbook_search"
    full = None if arguments.get("full_parent") else FULL_RESULTS
    return _clean(format_textbook_markdown(results, _clean(arguments["query"]), header=header,
                                           full_results=full, excerpt_chars=SHORT_EXCERPT_CHARS))


def _rerank_doc(r: dict, parent_text: str) -> str:
    """The passage the cross-encoder sees: what the caller would be shown.

    Same text the R5/R6 eval reranked (the rendered result body): the parent
    section cut to MAX_PARENT_RETURN_TOKENS, or a v3 table unit whole."""
    if r.get("table_id"):
        return _strip_heading_prefix(r["text"])
    text, _, _ = _truncate_text_to_tokens(parent_text or r.get("text", ""), MAX_PARENT_RETURN_TOKENS)
    return text


def _source_prior(r: dict) -> float:
    """Ranking prior for one result: guidelines and newer sources first when the
    cross-encoder scores are close (see RERANK_GUIDELINE_PRIOR in config)."""
    m = r.get("meta") or {}
    p = RERANK_GUIDELINE_PRIOR if m.get("corpus_type") == "guideline" else 0.0
    year = m.get("year")
    if RERANK_YEAR_PRIOR and year:
        p += RERANK_YEAR_PRIOR * min(max((int(year) - 2015) / 10, 0.0), 1.0)
    return p


def _rerank_pool(pool: list[dict], parents_table, query: str) -> tuple[list[dict], dict]:
    """Reorder `pool` by cross-encoder score. Soft: on any failure the pool is
    returned unchanged and the reason goes into the log entry."""
    t = time.time()
    try:
        pids = list(dict.fromkeys(r["parent_id"] for r in pool))
        prows = fetch_parents_by_id(parents_table, pids, PARENT_CACHE_COLUMNS)
        docs = [_rerank_doc(r, str((prows.get(r["parent_id"]) or {}).get("text", ""))) for r in pool]
        scores, info = RR.score(query, docs, max_length=RERANK_MAX_LENGTH)
    except RR.RerankUnavailable as e:
        return pool, {"applied": False, "reason": str(e)}
    except Exception as e:  # noqa: BLE001 -- never fail a search over the reranker
        return pool, {"applied": False, "reason": f"{type(e).__name__}: {str(e)[:160]}"}
    adjusted = [float(scores[i]) + _source_prior(pool[i]) for i in range(len(pool))]
    order = sorted(range(len(pool)), key=lambda i: -adjusted[i])
    out = []
    for i in order:
        r = dict(pool[i])
        r["rerank_score"] = round(float(scores[i]), 4)
        r["rank_before_rerank"] = i + 1
        if adjusted[i] != float(scores[i]):
            r["rerank_prior"] = round(adjusted[i] - float(scores[i]), 3)
        out.append(r)
    return out, {"applied": True, "pool": len(pool), "start": info.get("start"),
                 "service_ms": info.get("ms"), "total_ms": int((time.time() - t) * 1000)}


def _textbook_search_v2_raw(arguments: dict, ctx: dict | None = None,
                            corpus: str = "textbook") -> list[dict]:
    """v2 parent-child semantic search with dedup, parent context, observability.

    `corpus` picks the database: "textbook" (the main index) or "lecture" (the
    lecture-notes DB, same schema and model). Returns the structured result
    list; the Markdown rendering lives in the `_textbook_search_v2()` wrapper."""
    t0 = time.time()
    query = _clean(arguments["query"])
    n = min(arguments.get("n_results", 10), 50)
    book_filter = arguments.get("book") or arguments.get("course")
    full_parent = bool(arguments.get("full_parent", False))
    exclude_cowork = bool(arguments.get("exclude_cowork", True))
    include_superseded = bool(arguments.get("include_superseded", False))
    corpus_type = arguments.get("corpus_type") or None
    meta = books_meta.load(BOOKS_META_PATH) if corpus == "textbook" else {}

    chunks_table, parents_table = get_corpus_tables(corpus)
    if chunks_table is None:
        if corpus == "lecture":
            raise TextbookIndexMissing(f"Lecture index not found at {LECTURE_DB_PATH}.")
        raise TextbookIndexMissing("Textbook index not built. Run textbook_indexer.py (or corpus.py add) first.")

    # Embed query with Qwen3 instruction prefix; L2 normalize
    client = ollama.Client(host=OLLAMA_HOST)
    response = client.embed(
        model=TEXTBOOK_EMBEDDING_MODEL,
        input=[TEXTBOOK_QUERY_PREFIX + query],
        options={"num_ctx": OLLAMA_NUM_CTX},
    )
    query_embedding = response["embeddings"][0]
    # L2 normalize
    import math
    s = math.sqrt(sum(v * v for v in query_embedding))
    if s > 0:
        query_embedding = [v / s for v in query_embedding]

    # Cross-encoder rerank (textbook only, optional): build the usual result
    # list at a pool size of RERANK_POOL, score it, keep the top n. The eval
    # that justified it (R5/R6) measured exactly this: the n=50 list reranked.
    want_rerank = arguments.get("rerank")
    want_rerank = (TEXTBOOK_RERANK if want_rerank is None else bool(want_rerank))         and corpus == "textbook" and RR.enabled()
    n_pool = max(n, RERANK_POOL) if want_rerank else n

    # Fetch n*10 to give dedup room (Gemini r5 #3)
    fetch_limit = n_pool * 10
    # Retrieval mode: "vector", "hybrid" (vector + FTS fused by RRF) or "fts".
    # The server default comes from VAULT_SEARCH_TEXTBOOK_RETRIEVAL (textbook
    # only); a caller's `retrieval` argument overrides it (the eval harness uses
    # that). Non-vector modes need a native FTS index on the chunks `text`
    # column; without one the search falls back to vector and logs the reason.
    retrieval = str(arguments.get("retrieval")
                    or (TEXTBOOK_RETRIEVAL if corpus == "textbook" else "vector")).lower()
    if retrieval not in ("vector", "hybrid", "fts"):
        retrieval = "vector"
    # The keyword side matches the corpus language: an English rewrite of the
    # query (`query_en`) beats a Chinese query against English books.
    fts_text = arguments.get("query_en") or query
    where = S.combine(
        f"book = '{_escape_sql(book_filter)}'" if book_filter else None,
        books_meta.prefilter(corpus_type, meta) if corpus == "textbook" else None,
        # A course's _meta.md is bookkeeping (clip table, material paths), not
        # lecture content: never a lecture_search hit.
        lecture_meta.META_EXCLUDE_WHERE if corpus == "lecture" else None,
    )

    def _search(mode: str):
        if mode == "fts":
            sb = chunks_table.search(fts_text, query_type="fts").limit(fetch_limit)
        elif mode == "hybrid":
            sb = (chunks_table.search(query_type="hybrid")
                  .vector(query_embedding).text(fts_text)
                  .distance_type("cosine")
                  .rerank(_rrf_reranker()).limit(fetch_limit))
        else:
            sb = chunks_table.search(query_embedding).metric("cosine").limit(fetch_limit)
        if where:
            sb = sb.where(where, prefilter=True)
        return sb.to_pandas()

    retrieval_fallback = None
    try:
        df = _search(retrieval)
    except Exception as e:  # noqa: BLE001 -- e.g. no FTS index on this table
        if retrieval == "vector":
            raise
        retrieval_fallback = f"{retrieval}: {type(e).__name__}: {str(e)[:160]}"
        retrieval = "vector"
        df = _search("vector")

    # Score: cosine similarity = 1 - distance (since vectors L2-normalized)
    raw_results = []
    for pos, (_, row) in enumerate(df.iterrows(), 1):
        rec = {
            "id": _clean(str(row.get("id", ""))),
            "parent_id": _clean(str(row.get("parent_id", ""))),
            "file": _clean(str(row.get("file", ""))),
            "book": _clean(str(row.get("book", ""))),
            "chapter": _clean(str(row.get("chapter", ""))),
            "section_path": _clean(str(row.get("section_path", ""))),
            "page_start": int(row.get("page_start", 0) or 0),
            "page_end": int(row.get("page_end", 0) or 0),
            "chunk_kind": _clean(str(row.get("chunk_kind", ""))),
            "chunk_idx": int(row.get("chunk_idx", 0) or 0),
            "n_siblings": int(row.get("n_siblings", 0) or 0),
            "token_count": int(row.get("token_count", 0) or 0),
            "heading_origin": _clean(str(row.get("heading_origin", ""))),
            "figure_ids": [_clean(str(s)) for s in (row.get("figure_ids") if row.get("figure_ids") is not None else [])],
            "has_figure_ref": bool(row.get("has_figure_ref", False)),
            "text": _clean(str(row.get("text", ""))),
            "similarity": _row_similarity(row, query_embedding),
            **_row_leg_fields(row, retrieval, pos),
        }
        # v3 provenance columns (textbook_indexer.py); absent on a v2 index.
        for k in V3_RESULT_FIELDS:
            v = _opt(row, k)
            if v is not None:
                rec[k] = v
        raw_results.append(rec)

    # Cowork exclusion (default true) — drop derivative notes before dedup
    if exclude_cowork:
        raw_results = [
            r for r in raw_results
            if not _is_cowork_path(r.get("book", "")) and not _is_cowork_path(r.get("file", ""))
        ]

    # Book metadata (books.json), joined here at query time: hide superseded /
    # derivative sources unless asked, filter by corpus_type, and let tier /
    # year break similarity ties. The lecture DB has no book table.
    n_before_meta = len(raw_results)
    if corpus == "textbook":
        books_meta.annotate(raw_results, meta)
        _index_meta_fallback(raw_results)
        raw_results = [r for r in raw_results if books_meta.visible(r, include_superseded, corpus_type)]
        if retrieval == "vector":  # fused rankings are not ordered by similarity
            raw_results = books_meta.tie_break(raw_results)
        # The unit a citation names (a guideline's own folder, not "_Guidelines")
        # and the lineage that ties editions of one book together.
        for r in raw_results:
            src = r.get("source") or PV.source_key(r["book"], r["file"])
            r["source"] = src
            r["lineage"] = r.get("lineage") or PV.lineage_key(src, meta.get(src))
    hidden_by_meta = n_before_meta - len(raw_results)

    # Dedup: max children per parent
    parent_count: dict[str, int] = {}
    deduped: list[dict] = []
    for r in raw_results:
        pid = r["parent_id"]
        if parent_count.get(pid, 0) >= MAX_CHILDREN_PER_PARENT:
            continue
        parent_count[pid] = parent_count.get(pid, 0) + 1
        deduped.append(r)

    # Soft book diversity: only enforce max_per_book if >50% from one book.
    # Textbook: editions of one book count as one (lineage), each guideline
    # counts on its own, and when the cap leaves fewer than n results the
    # capped ones are appended back in rank order instead of returning short.
    div_key = "lineage" if corpus == "textbook" else "book"
    diversity_backfilled = 0
    if not book_filter and deduped:
        from collections import Counter
        bk_counter = Counter(r.get(div_key) or r["book"] for r in deduped)
        top_book, top_count = bk_counter.most_common(1)[0]
        if top_count / len(deduped) > SOFT_BOOK_DIVERSITY_THRESHOLD:
            book_count: dict[str, int] = {}
            soft_filtered = []
            capped = []
            for r in deduped:
                key = r.get(div_key) or r["book"]
                if book_count.get(key, 0) >= DEFAULT_MAX_PER_BOOK:
                    capped.append(r)
                    continue
                book_count[key] = book_count.get(key, 0) + 1
                soft_filtered.append(r)
            if corpus == "textbook" and len(soft_filtered) < n_pool:
                extra = capped[:n_pool - len(soft_filtered)]
                diversity_backfilled = len(extra)
                soft_filtered += extra
            deduped = soft_filtered

    deduped = deduped[:n_pool]
    rerank_info = None
    if want_rerank:
        deduped, rerank_info = _rerank_pool(deduped, parents_table, query)
    deduped = deduped[:n]

    # Group by unique parent for budget allocation (Gemini r6 #2)
    # Top-1 unique parent gets full (up to ABSOLUTE_PARENT_MAX_RETURN_TOKENS),
    # subsequent shrink progressively.
    seen_parent_ids: list[str] = []
    parent_score: dict[str, float] = {}
    for r in deduped:
        pid = r["parent_id"]
        if pid not in parent_score:
            parent_score[pid] = r["similarity"]
            seen_parent_ids.append(pid)
        # else keep first (highest) score — already sorted

    # Budget allocation per unique parent
    budget_per_parent: dict[str, int] = {}
    remaining_budget = MAX_TOTAL_PARENT_RETURN_TOKENS if full_parent else (n * MAX_PARENT_RETURN_TOKENS)
    for rank, pid in enumerate(seen_parent_ids):
        if not full_parent:
            budget_per_parent[pid] = MAX_PARENT_RETURN_TOKENS
            continue
        if rank == 0:
            quota = ABSOLUTE_PARENT_MAX_RETURN_TOKENS
        elif rank == 1:
            quota = 2000
        else:
            # Progressively shrink for top-3..N
            quota = max(400, remaining_budget // max(1, len(seen_parent_ids) - rank))
        quota = min(quota, ABSOLUTE_PARENT_MAX_RETURN_TOKENS, remaining_budget)
        budget_per_parent[pid] = quota
        remaining_budget = max(0, remaining_budget - quota)

    # One round trip for exactly the parents this search returns
    parent_rows = fetch_parents_by_id(parents_table, seen_parent_ids, PARENT_CACHE_COLUMNS)

    # Apply budget to enrich results with parent_text
    formatted_results = []
    for r in deduped:
        pid = r["parent_id"]
        parent_data = parent_rows.get(pid)
        parent_text_full = ""
        parent_token_count = 0
        if parent_data:
            parent_text_full = str(parent_data.get("text", ""))
            parent_token_count = int(parent_data.get("token_count", 0) or 0)
        budget = budget_per_parent.get(pid, MAX_PARENT_RETURN_TOKENS)
        if r.get("table_id"):
            # A table unit (v3) comes back whole, not its surrounding parent:
            # a dose row without its header is not citable.
            parent_text_full = _strip_heading_prefix(r["text"])
            parent_token_count = r["token_count"]
            budget = max(budget, ABSOLUTE_PARENT_MAX_RETURN_TOKENS)
        truncated_text, was_truncated, returned_tokens = _truncate_text_to_tokens(parent_text_full, budget)

        # API surface: keep legacy field 'page' as page_start; add new fields
        out = {
            "file": r["file"],
            "book": r["book"],
            "chapter": r["chapter"],
            "section": r["section_path"],  # legacy field name
            "section_path": r["section_path"],
            "page": r["page_start"],  # legacy
            "page_start": r["page_start"],
            "page_end": r["page_end"],
            "text": r["text"][:300],  # legacy 300-char excerpt
            "similarity": r["similarity"],
            **({k: r[k] for k in ("retrieved_by", "vector_rank", "fts_rank",
                                  "rerank_score", "rank_before_rerank") if k in r}),
            "parent_id": r["parent_id"],
            "parent_text": _clean(truncated_text),
            "parent_truncated": was_truncated,
            "parent_return_tokens": returned_tokens,
            "parent_original_tokens": parent_token_count,
            "chunk_kind": r["chunk_kind"],
            "chunk_idx": r["chunk_idx"],
            "n_siblings": r["n_siblings"],
            "token_count": r["token_count"],
            "heading_origin": r["heading_origin"],
            "figure_ids": r["figure_ids"],
            "has_figure_ref": r["has_figure_ref"],
            "corpus": corpus,
            "meta": r.get("meta", {}),
        }
        if corpus == "textbook":
            out.update(_provenance_fields(r, parent_text_full))
        formatted_results.append(out)

    # Lecture entries carry speaker / date / course in their `Source:` line,
    # which sits in the entry's H1 parent rather than in every hit.
    if corpus == "lecture" and formatted_results:
        src = lecture_meta.source_by_file(
            parents_table, [r["file"] for r in formatted_results], _escape_sql,
            corpus_root=textbook_corpus_root(LECTURE_DB_PATH))
        for r in formatted_results:
            r.update(src.get(r["file"], {"date": "", "speaker": "", "course_title": "", "source_line": ""}))

    # Compute observability metrics
    latency_ms = int((time.time() - t0) * 1000)
    top_score = formatted_results[0]["similarity"] if formatted_results else 0
    score_gap = (
        formatted_results[0]["similarity"] - formatted_results[1]["similarity"]
        if len(formatted_results) >= 2 else 0
    )
    similarities = [r["similarity"] for r in formatted_results]
    if len(similarities) >= 2:
        mean_s = sum(similarities) / len(similarities)
        score_std = (sum((s - mean_s) ** 2 for s in similarities) / len(similarities)) ** 0.5
    else:
        score_std = 0.0
    raw_unique = len({r["parent_id"] for r in raw_results}) / max(1, len(raw_results))
    deduped_unique = len({r["parent_id"] for r in formatted_results}) / max(1, len(formatted_results)) if formatted_results else 0

    log_entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "query": query,
        "n_requested": n,
        "book_filter": book_filter,
        "full_parent": full_parent,
        "embedding_model": TEXTBOOK_EMBEDDING_MODEL,
        "chunking_version": CHUNKING_VERSION,
        "tokenizer_version": "Qwen3-Embedding-0.6B",
        "query_template_version": QUERY_TEMPLATE_VERSION,
        "embedding_prompt_variant": "no_doc_prefix",
        "overlap_tokens": CHILD_OVERLAP_TOKENS,
        "child_target_tokens": CHILD_TARGET_TOKENS,
        "top_score": round(top_score, 4),
        "score_gap_top1_top2": round(score_gap, 4),
        "score_std_topN": round(score_std, 4),
        "raw_parent_hit_rate": round(raw_unique, 3),
        "post_dedup_parent_hit_rate": round(deduped_unique, 3),
        "top_chunk_ids": [r["parent_id"] for r in formatted_results[:5]],
        # Rank order, not a set: a set's order follows PYTHONHASHSEED.
        "top_books": list(dict.fromkeys(r["book"] for r in formatted_results[:5])),
        "latency_ms": latency_ms,
        "corpus": corpus,
        "n_returned": len(formatted_results),
        "corpus_type_filter": corpus_type,
        "retrieval": retrieval,
        "retrieval_fallback": retrieval_fallback,
        "rerank": rerank_info,
        "query_en": arguments.get("query_en") or None,
        "diversity_backfilled": diversity_backfilled,
        "hidden_by_books_meta": hidden_by_meta,
    }
    _log(_lecture_logger if corpus == "lecture" else _search_logger, log_entry, ctx)

    return formatted_results


class NoVaultIndex(Exception):
    """Neither index is built — a setup problem, not a search failure."""


def _folder_where(folder: str | None, scope_where: str | None) -> str | None:
    return S.combine(f"folder = '{_escape_sql(folder)}'" if folder else None, scope_where)


def _vault_retrieve_v1(query: str, folder: str | None, fetch_n: int,
                       include_excerpt: bool, scope_where: str | None = None) -> list[dict]:
    """Legacy retrieval: the `vault` table, one tier, heading-sized chunks."""
    db = open_db()
    if TABLE_NAME not in db.table_names():
        # A v2-only install with the flag off lands here. Say which index is
        # missing and how to reach the one that does exist, rather than
        # surfacing LanceDB's "Table 'vault' was not found".
        if VCHUNKS_TABLE in db.table_names():
            raise NoVaultIndex(
                f"The v1 '{TABLE_NAME}' table does not exist, but the v2 index does. "
                f"Enable v2 by creating the flag file: {VAULT_V2_FLAG}"
            )
        raise NoVaultIndex(
            "No vault index found. Build one with `python server/indexer.py` (v1) "
            "or `python server/vault_indexer.py` (v2)."
        )
    table = get_table()
    query_embedding = embed_query(query)
    search_builder = table.search(query_embedding).metric("cosine").limit(fetch_n)
    where = _folder_where(folder, scope_where)
    if where:
        search_builder = search_builder.where(where, prefilter=True)
    results_df = search_builder.to_pandas()
    return format_results(results_df, include_excerpt=include_excerpt)


NGRAM_MIGRATE_HINT = "run `python server/vault_indexer.py --migrate-ngram`"


def vault_fts_column(table) -> tuple[str, str | None]:
    """(full-text column for a hybrid vault search, note on what is missing).

    VAULT_FTS_COLUMN "auto" picks the n-gram column when the table has it and
    `text` otherwise. The note is None when the n-gram search is fully set up;
    otherwise it says why not and how to fix it. The search still runs either
    way (LanceDB scans a column that has no index), just not as measured.
    """
    names = set(table.schema.names)
    col = VAULT_FTS_COLUMN
    if col == "auto":
        if VAULT_NGRAM_COLUMN not in names:
            return "text", (f"no {VAULT_NGRAM_COLUMN} column (index built before 3.5.0); "
                            f"full-text runs on text: {NGRAM_MIGRATE_HINT}")
        col = VAULT_NGRAM_COLUMN
    if col == VAULT_NGRAM_COLUMN and col in names:
        try:
            indexed = any(col in (i.columns or []) and str(i.index_type).upper() == "FTS"
                          for i in table.list_indices())
        except Exception:  # noqa: BLE001 -- unknown is not "missing"
            indexed = True
        if not indexed:
            return col, f"{col} has no full-text index: {NGRAM_MIGRATE_HINT}"
    return col, None


def _vault_retrieve_v2(query: str, folder: str | None, fetch_n: int,
                       include_excerpt: bool, scope_where: str | None = None,
                       retrieval: str = "vector", keep_ids: bool = False) -> list[dict]:
    """v2 retrieval: vault_chunks_v2, child hit → parent text as the excerpt.

    `retrieval="hybrid"` fuses the vector ranking with a full-text ranking on
    the column `vault_fts_column` picks (RRF), as textbook_search does; the
    fused score goes in `_fused` and rows keep cosine `similarity`. A hybrid
    search that errors falls back to vector and records why in `_fallback` on
    the first row; that row also carries `_fts_column` and, when the n-gram
    search is not fully set up, `_fts_note`. Use `pop_vault_run_info`. `keep_ids` adds
    `_pid` (parent id) for callers that group sections; both are internal and
    popped before anything leaves the server.
    """
    chunks_table = get_vault_chunks_table()
    if chunks_table is None:
        raise RuntimeError(f"v2 index enabled but table '{VCHUNKS_TABLE}' is missing")

    client = get_ollama()
    response = client.embed(
        model=VAULT_V2_MODEL,
        input=[VAULT_QUERY_PREFIX + query],
        options={"num_ctx": OLLAMA_NUM_CTX},
    )
    import math
    qe = response["embeddings"][0]
    s = math.sqrt(sum(v * v for v in qe))
    if s > 0:
        qe = [v / s for v in qe]

    where = _folder_where(folder, scope_where)

    hybrid = str(retrieval).lower() == "hybrid"
    fts_col, fts_note = vault_fts_column(chunks_table) if hybrid else (None, None)

    def _search(mode: str):
        if mode == "hybrid":
            sb = (chunks_table.search(query_type="hybrid", fts_columns=fts_col)
                  .vector(qe).text(query).distance_type("cosine")
                  .rerank(_rrf_reranker()).limit(fetch_n))
        else:
            sb = chunks_table.search(qe).metric("cosine").limit(fetch_n)
        if where:
            sb = sb.where(where, prefilter=True)
        return sb.to_pandas()

    fallback = None
    if hybrid:
        try:
            df = _search("hybrid")
        except Exception as e:  # noqa: BLE001 -- e.g. no FTS index on this table
            fallback = f"hybrid: {type(e).__name__}: {str(e)[:160]}"
            hybrid = False
            df = _search("vector")
    else:
        df = _search("vector")

    formatted = []
    parent_seen: dict[str, int] = {}
    pending: list[tuple[dict, str, str]] = []  # (entry, parent_id, child-text fallback)
    for pos, (_, row) in enumerate(df.iterrows(), 1):
        pid = str(row.get("parent_id", ""))
        # Same cap the textbook side uses: several children of one parent say
        # the same thing, and each one costs a result slot.
        if parent_seen.get(pid, 0) >= MAX_CHILDREN_PER_PARENT:
            continue
        parent_seen[pid] = parent_seen.get(pid, 0) + 1
        entry = {
            "file": _clean(str(row.get("file", ""))),
            "note": _clean(str(row.get("note", ""))),
            "section": _clean(str(row.get("section_path", ""))),
            "folder": _clean(str(row.get("folder", ""))),
            "tags": _clean(str(row.get("tags", ""))),
            "similarity": (_row_similarity(row, qe) if hybrid
                           else round(max(0, 1 - float(row.get("_distance", 0))), 4)),
            "mtime": float(row["mtime"]) if row.get("mtime") is not None else None,
            **_row_leg_fields(row, "hybrid" if hybrid else "vector", pos),
        }
        if hybrid:
            entry["_fused"] = float(row.get("_relevance_score", 0) or 0)
        if keep_ids:
            entry["_pid"] = pid
            entry["_child"] = str(row.get("text", ""))
        if include_excerpt:
            pending.append((entry, pid, str(row.get("text", ""))))
        formatted.append(entry)
    if fallback and formatted:
        formatted[0]["_fallback"] = fallback
    elif fts_note and formatted:
        formatted[0]["_fts_note"] = fts_note
    if hybrid and formatted:
        formatted[0]["_fts_column"] = fts_col

    if pending:
        parent_rows = fetch_vault_parents([pid for _, pid, _ in pending])
        for entry, pid, child_text in pending:
            parent = parent_rows.get(pid)
            text = str(parent.get("text", "")) if parent else child_text
            entry["excerpt"] = _clean(vault_excerpt(text))
    return formatted


def pop_vault_run_info(rows: list[dict]) -> dict:
    """Take the run-level keys `_vault_retrieve_v2` puts on its first row
    (fallback reason, FTS column, FTS note) off every row; return them."""
    info: dict = {}
    for r in rows:
        for k in ("_fallback", "_fts_column", "_fts_note"):
            if k in r:
                info[k] = r.pop(k)
    return info


def vault_excerpt(section_text: str) -> str:
    """The v2 excerpt: the whole matched section unless VAULT_EXCERPT_CHARS caps it.

    A head-of-section cut is the wrong unit: the child that matched can sit
    anywhere in its parent, so a fixed head drops it as often as it keeps it.
    """
    if VAULT_EXCERPT_CHARS > 0:
        return section_text[:VAULT_EXCERPT_CHARS]
    return section_text


_warned: set[str] = set()


def _warn_once(msg: str) -> None:
    """A setup problem worth one line in the server log, not one per query."""
    if msg not in _warned:
        _warned.add(msg)
        logging.getLogger(__name__).warning(f"[vault_search] {msg}")


class ScopeRefused(Exception):
    """The requested/default scope cannot be applied — refuse, never search wide."""


def resolve_scope(arguments: dict) -> tuple[str, dict, str | None]:
    """(scope name, scope map, SQL clause) for a vault call.

    The default comes from the server config, so a caller that never mentions
    scope gets the configured default — not the whole vault.
    """
    try:
        smap, default = S.load_scope_config(SCOPE_MAP_PATH, DEFAULT_SCOPE_ENV)
        sc = S.resolve(arguments.get("scope"), smap, default)
    except S.ScopeError as e:
        raise ScopeRefused(str(e)) from e
    return sc, smap, S.where_clause(sc, smap)


def _graph_folder(meta: dict, note: str) -> str:
    return (meta.get(note) or {}).get("folder", "")


def _vault_search_raw(arguments: dict, ctx: dict | None = None) -> dict:
    """vault_search without the Markdown: v1/v2 retrieval, scope, rerank, graph.

    Returns {"results", "graph_linked", "entities", "relations", "scope"}.
    Shared by the MCP tool and the chat context builder so both see the same
    ranking. Raises NoVaultIndex / ScopeRefused.
    """
    if VAULT_PATH is None:
        raise NoVaultIndex(NO_VAULT_MESSAGE)
    t0 = time.time()
    query = _clean(arguments["query"])
    n = min(arguments.get("n_results", 10), 30)
    folder = arguments.get("folder")
    include_excerpt = arguments.get("include_excerpt", False)
    exclude_cowork = bool(arguments.get("exclude_cowork", True))
    sc, smap, scope_where = resolve_scope(arguments)
    # Not in the tool schema: server defaults from config, overridable per call
    # (the eval harness compares settings without restarting the server).
    retrieval = str(arguments.get("retrieval") or VAULT_RETRIEVAL).lower()
    try:
        k_sections = max(1, int(arguments.get("sections_per_note") or VAULT_SECTIONS_PER_NOTE))
    except (TypeError, ValueError):
        k_sections = 1

    use_v2 = vault_v2_active()
    fallback_reason = None
    if use_v2:
        try:
            # v2 needs more dedup room: child chunks are denser, so a given
            # number of hits covers fewer distinct notes.
            formatted = _vault_retrieve_v2(query, folder, min(n * 10, 150), include_excerpt, scope_where,
                                           retrieval=retrieval, keep_ids=k_sections > 1)
        except Exception as e:
            # v2 index missing or broken → serve v1 rather than fail the
            # call. Recorded in the log so a silent downgrade stays visible.
            use_v2 = False
            fallback_reason = f"{type(e).__name__}: {e}"
            formatted = _vault_retrieve_v1(query, folder, min(n * 5, 100), include_excerpt, scope_where)
    else:
        formatted = _vault_retrieve_v1(query, folder, min(n * 5, 100), include_excerpt, scope_where)

    run_info = pop_vault_run_info(formatted)
    if run_info.get("_fts_note"):
        _warn_once(run_info["_fts_note"])

    # Belt and braces: the prefilter already applied the scope; this re-check
    # costs nothing and keeps a backend that ignored the WHERE from leaking.
    formatted = [r for r in formatted if S.folder_in_scope(r.get("folder"), sc, smap)]

    raw_count = len(formatted)
    raw_unique_notes = len({r["note"] for r in formatted}) / max(1, raw_count)

    # Cowork exclusion (default true) — drop derivative notes
    if exclude_cowork:
        formatted = [
            r for r in formatted
            if not _is_cowork_path(r.get("file", "") or r.get("note", ""))
            and not _is_cowork_path(r.get("folder", ""))
        ]

    retrieval_fallback = run_info.get("_fallback")
    fused = any("_fused" in r for r in formatted)

    # Deduplicate by note name, keeping highest similarity. With
    # sections_per_note > 1 a note keeps its first hit as the result and the
    # next distinct sections (in rank order) are appended to its excerpt.
    # `split_sections` (internal, for broad_search) also hands back each kept section on
    # its own as `parts` ({section, excerpt, hit}), so the caller can rank them one by one.
    split_sections = bool(arguments.get("split_sections")) and include_excerpt

    def _part(row: dict) -> dict:
        return {"section": row.get("section", ""), "excerpt": row.get("excerpt", ""),
                "hit": row.get("_child", "")}

    seen_notes: dict[str, dict] = {}
    deduped = []
    for r in formatted:
        note = r["note"]
        first = seen_notes.get(note)
        if first is None:
            seen_notes[note] = r
            r["_sections"] = [r.get("_pid")]
            if split_sections:
                r["parts"] = [_part(r)]
            deduped.append(r)
        elif (k_sections > 1 and len(first["_sections"]) < k_sections
              and r.get("_pid") not in first["_sections"]):
            first["_sections"].append(r.get("_pid"))
            if split_sections:
                first["parts"].append(_part(r))
            if include_excerpt and r.get("excerpt"):
                first["excerpt"] = (first.get("excerpt", "")
                                    + f"\n\n[{r.get('section', '')}]\n" + r["excerpt"])
    for r in formatted:
        r.pop("_sections", None)
        r.pop("_pid", None)
        child = r.pop("_child", None)
        if child:
            r["hit"] = child           # the passage that matched: a cut excerpt starts there

    # Rerank with path + recency + relation weighting. A hybrid ranking is
    # ordered by its fused (RRF) score under the same weights; `similarity`
    # stays the cosine either way.
    boost_recent = arguments.get("boost_recent", True)
    include_archived = arguments.get("include_archived", False)
    graph = get_graph()
    graph_relations = graph.get("extracted_relations", [])
    deduped = rerank(deduped, boost_recent=boost_recent, include_archived=include_archived,
                     query=query, graph_relations=graph_relations,
                     rank_key="_fused" if fused else None)

    # Trim to requested n after dedup + rerank
    deduped = deduped[:n]

    # Graph expansion: PPR (personalized PageRank) seeded on the top semantic
    # hits ranks multi-hop linked notes by graph proximity — replaces the old
    # naive 1-hop neighbor expansion (sparse-bridge recall@10 ~60% -> ~84%).
    # Linked notes outside the scope are dropped: a scoped search must not
    # surface out-of-scope titles through the side door.
    result_notes = {r["note"] for r in deduped}
    adjacency = graph.get("adjacency", {})
    gmeta = graph.get("metadata", {})
    ppr_ranked = personalized_pagerank(
        adjacency,
        [r["note"] for r in deduped[:5]],
        top_k=15 if sc == S.ALL else 40,
        exclude=result_notes,
    )
    graph_suggested = [nn for nn, _ in ppr_ranked
                       if S.folder_in_scope(_graph_folder(gmeta, nn), sc, smap)][:15]

    # Remove internal mtime field from output
    for r in deduped:
        r.pop("mtime", None)
        r.pop("raw_similarity", None)

    # Attach extracted entities + relations for result notes
    result_note_names = list(dict.fromkeys(r["note"] for r in deduped))
    entities_data = find_entities_for_notes(
        graph.get("extracted_entities", {}), result_note_names
    )
    relations = find_relations_for_notes(
        graph_relations, set(result_note_names)
    )

    # Observability — mirrors the textbook search log's fields
    sims = [r.get("similarity") for r in deduped if isinstance(r.get("similarity"), (int, float))]
    top_score = sims[0] if sims else 0.0
    score_gap = (sims[0] - sims[1]) if len(sims) >= 2 else 0.0
    if len(sims) >= 2:
        mean_s = sum(sims) / len(sims)
        score_std = (sum((x - mean_s) ** 2 for x in sims) / len(sims)) ** 0.5
    else:
        score_std = 0.0
    log_entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "query": query,
        "n_requested": n,
        "folder_filter": folder,
        "scope": sc,
        "index_version": "v2" if use_v2 else "v1",
        "embedding_model": VAULT_V2_MODEL if use_v2 else EMBEDDING_MODEL,
        "query_template_version": VAULT_QUERY_TEMPLATE_VERSION if use_v2 else "v1-noprefix",
        "v2_fallback_reason": fallback_reason,
        "retrieval": ("hybrid" if fused else "vector") if use_v2 else "v1",
        "retrieval_fallback": retrieval_fallback,
        "fts_column": run_info.get("_fts_column"),
        "fts_note": run_info.get("_fts_note"),
        "sections_per_note": k_sections,
        "top_score": round(top_score, 4),
        "score_gap_top1_top2": round(score_gap, 4),
        "score_std_topN": round(score_std, 4),
        "raw_note_hit_rate": round(raw_unique_notes, 3),
        "n_returned": len(deduped),
        "top_notes": [r.get("note", "") for r in deduped[:5]],
        "latency_ms": int((time.time() - t0) * 1000),
    }
    _log(_vault_logger, log_entry, ctx)

    return {"results": deduped, "graph_linked": graph_suggested[:10],
            "entities": entities_data, "relations": relations, "scope": sc}


def _vault_search(arguments: dict, ctx: dict | None = None) -> str:
    """vault_search: structured search, rendered as compact Markdown."""
    query = _clean(arguments["query"])
    try:
        out = _vault_search_raw(arguments, ctx)
    except (NoVaultIndex, ScopeRefused) as e:
        return str(e)
    # The extracted entities / relations are noisy and were half of a default reply's
    # characters; they come back on request only.
    details = bool(arguments.get("include_graph_details", False))
    return _clean(format_vault_markdown(
        out["results"], query,
        include_excerpt=arguments.get("include_excerpt", False),
        graph_linked=out["graph_linked"] or None,
        entities=(out["entities"] or None) if details else None,
        relations=(out["relations"] or None) if details else None,
        full_results=FULL_RESULTS, excerpt_chars=SHORT_EXCERPT_CHARS,
    ))


def _lexical_accepts(corpus: str, corpus_type: str | None, scope: str | None) -> dict[str, dict]:
    """What the lexical sweep may show of one corpus: {file: info} for every file the index
    holds that a search of that corpus would show too (not a superseded edition, in the vault
    scope, not a cowork copy). Read from the parents table: one pass, about 0.1 s."""
    if corpus == "vault":
        db = open_db()
        if VPARENTS_TABLE not in db.table_names():
            raise BS.CorpusUnavailable("vault index missing")
        try:
            sc, smap, _where = resolve_scope({"scope": scope} if scope else {})
        except ScopeRefused as e:
            raise BS.CorpusUnavailable(str(e)[:160]) from None
        t = db.open_table(VPARENTS_TABLE)
        df = t.search().select(["file", "note", "folder"]).limit(t.count_rows()).to_pandas().drop_duplicates("file")
        out = {}
        for f, note, folder in zip(df["file"], df["note"], df["folder"]):
            f, note, folder = _clean(str(f)), _clean(str(note)), _clean(str(folder or ""))
            if _is_cowork_path(f or note) or _is_cowork_path(folder) or not S.folder_in_scope(folder, sc, smap):
                continue
            out[f.replace("\\", "/")] = {"title": note, "folder": folder, "raw": {"file": f, "note": note}}
        return out
    _chunks, parents = get_corpus_tables(corpus)
    if parents is None:
        raise BS.CorpusUnavailable(f"{corpus} index missing")
    names = set(parents.schema.names)
    cols = [c for c in ("file", "book", "edition", "year", "tier") if c in names]
    df = parents.search().select(cols).limit(parents.count_rows()).to_pandas().drop_duplicates("file")
    meta = books_meta.load(BOOKS_META_PATH) if corpus == "textbook" else {}
    out = {}
    for rec in df.to_dict("records"):
        rec = {k: (None if v != v else v) for k, v in rec.items()}      # NaN -> None
        f = _clean(str(rec.get("file", ""))).replace("\\", "/")
        raw = {"file": f, "book": _clean(str(rec.get("book") or ""))}
        for k in ("edition", "year", "tier"):
            if rec.get(k) is not None:
                raw[k] = int(rec[k]) if k in ("year", "tier") else rec[k]
        if _is_cowork_path(raw["book"]) or _is_cowork_path(f):
            continue
        if corpus == "textbook":
            books_meta.annotate([raw], meta)
            _index_meta_fallback([raw])
            if not books_meta.visible(raw, False, corpus_type):
                continue
        elif f == lecture_meta.META_FILENAME or f.endswith("/" + lecture_meta.META_FILENAME):
            continue
        out[f] = {"title": raw["book"], "raw": raw}
    return out


def _lexical_extras(terms: list[str], wanted: list[str], corpus_type: str | None, scope: str | None):
    """The `extras` callable of BS.collect: ripgrep the terms over the corpus folders, keep the
    best LX.MAX_UNITS files, return their windows as candidates (plus notes)."""
    def run():
        t0 = time.time()
        rg = LX.find_rg()
        if rg is None:
            return [], ["lexical sweep skipped: ripgrep not found (put `rg` on PATH or set VAULT_SEARCH_RG)"]
        roots = {}
        if "textbook" in wanted:
            roots["textbook"] = textbook_corpus_root()
        if "lecture" in wanted and lecture_enabled():
            roots["lecture"] = textbook_corpus_root(LECTURE_DB_PATH)
        if "vault" in wanted and VAULT_PATH is not None:
            roots["vault"] = str(VAULT_PATH)
        notes, hits, accepts = [], {}, {}
        for corpus, root in roots.items():
            if not root or not Path(root).is_dir():
                notes.append(f"lexical sweep: {corpus} not scanned (corpus folder unknown here)")
                continue
            try:
                accepts[corpus] = _lexical_accepts(corpus, corpus_type, scope)
                found, complete = LX.scan(root, terms, rg)
                if not complete:
                    notes.append(f"lexical sweep: {corpus} scan stopped after {LX.SCAN_TIMEOUT:.0f} s, "
                                 "its matches are incomplete (the next call is faster: the files are cached by then)")
            except BS.CorpusUnavailable as e:
                notes.append(f"lexical sweep: {corpus} not scanned ({e})")
                continue
            except Exception as e:  # noqa: BLE001 — ripgrep timeout, unreadable folder ...
                notes.append(f"lexical sweep: {corpus} not scanned ({type(e).__name__}: {str(e)[:120]})")
                continue
            hits[corpus] = {f: d for f, d in found.items() if f in accepts[corpus]}
        kept = LX.cut(hits)
        cands = [c for corpus, h in kept.items()
                 for c in LX.candidates(corpus, roots[corpus], terms, h, accepts[corpus].get)]
        n_files = sum(len(h) for h in kept.values())
        notes.append(f"lexical sweep: {len(terms)} terms matched {sum(len(h) for h in hits.values())} files, "
                     f"{n_files} kept ({', '.join(f'{len(h)} {c}' for c, h in kept.items() if h) or 'none'}), "
                     f"{time.time() - t0:.1f} s")
        return cands, notes
    return run


def _broad_search(arguments: dict, ctx: dict | None = None) -> str:
    """broad_search: one call, every corpus, every phrasing, one reranked list (see broad_search.py)."""
    t0 = time.time()
    question = _clean(str(arguments.get("question") or arguments.get("query") or "")).strip()
    if not question:
        return json.dumps({"error": "broad_search needs a `question`"})
    try:
        n = max(1, min(int(arguments.get("n_results") or BS.DEFAULT_N), BS.MAX_N))
        excerpt_chars = max(0, int(arguments.get("excerpt_chars") or BS.EXCERPT_CHARS))
        # not in the tool schema: per-call overrides for measuring one change at a time
        vault_sections = max(1, int(arguments.get("vault_sections") or BS.VAULT_SECTIONS))
        pool_per_corpus = int(arguments["pool_per_corpus"]) if arguments.get("pool_per_corpus") else None
    except (TypeError, ValueError):
        return json.dumps({"error": "n_results and excerpt_chars must be integers"})
    queries = BS.clean_queries(question, [_clean(q) for q in (arguments.get("queries") or []) if isinstance(q, str)])
    notes: list[str] = []
    rewrite_ms = None
    terms = LX.clean_terms(arguments.get("terms"))
    if len(queries) == 1 and arguments.get("rewrite", True) and BROAD_REWRITE_CMD:
        tr = time.time()
        rew, rterms, note = BS.rewrite_with_terms(question, BROAD_REWRITE_N, BROAD_REWRITE_CMD, BROAD_REWRITE_TIMEOUT)
        rewrite_ms = int((time.time() - tr) * 1000)
        queries = BS.clean_queries(question, rew)
        terms = LX.clean_terms(terms + rterms)
        if note:
            notes.append(note)
    elif len(queries) == 1 and not BROAD_REWRITE_CMD:
        notes.append("only the question was searched: pass your own phrasings in `queries` to widen the net")
    wanted = [c for c in (arguments.get("corpora") or BS.CORPORA) if c in BS.CORPORA] or list(BS.CORPORA)
    corpus_type = arguments.get("corpus_type") or None

    def passage_searcher(corpus):
        def go(q):
            args = {"query": q, "n_results": BS.PER_QUERY_N, "rerank": False}
            if corpus_type and corpus == "textbook":
                args["corpus_type"] = corpus_type
            try:
                rows = _textbook_search_v2_raw(args, ctx, corpus=corpus)
            except TextbookIndexMissing as e:
                raise BS.CorpusUnavailable(str(e)) from None
            return [BS.normalize_passage(r, corpus) for r in rows]
        return go

    def vault_searcher(q):
        args = {"query": q, "n_results": BS.PER_QUERY_N, "include_excerpt": True,
                "sections_per_note": vault_sections, "split_sections": vault_sections > 1}
        if arguments.get("scope"):
            args["scope"] = arguments["scope"]
        try:
            rows = _vault_search_raw(args, ctx)["results"]
        except (NoVaultIndex, ScopeRefused) as e:
            raise BS.CorpusUnavailable(str(e)[:160]) from None
        return [c for r in rows for c in BS.vault_candidates(r)]

    searchers = {}
    if "textbook" in wanted:
        searchers["textbook"] = passage_searcher("textbook")
    if "lecture" in wanted and lecture_enabled():
        searchers["lecture"] = passage_searcher("lecture")
    if "vault" in wanted and VAULT_PATH is not None:
        searchers["vault"] = vault_searcher

    scorer = None
    want_rerank = arguments.get("rerank")
    if (TEXTBOOK_RERANK if want_rerank is None else bool(want_rerank)) and RR.enabled():
        def scorer(q, docs):
            return RR.score(q, docs, max_length=RERANK_MAX_LENGTH)[0]

    def prior(c):
        return _source_prior(c["raw"]) if c["corpus"] == "textbook" else 0.0

    extras = (_lexical_extras(terms, wanted, corpus_type, arguments.get("scope"))
              if terms and arguments.get("lexical", True) else None)
    # With a grade command the list is graded before it is returned: the top GRADE_DEPTH units
    # (or n_results, if larger) are graded and those below GRADE_KEEP are dropped.
    grading = bool(GRADE_CMD) and arguments.get("grade", True) is not False
    depth = max(n, min(GRADE_DEPTH, BS.MAX_N)) if grading else n
    out = BS.collect(question, queries, searchers, n_results=depth, scorer=scorer, prior=prior, extras=extras,
                     merge=bool(arguments.get("merge_units", True)),
                     parallel=bool(arguments.get("parallel", True)), pool_per_corpus=pool_per_corpus)
    out["notes"] = notes + out["notes"]
    grade_ms = None
    if grading and out["results"]:
        tg = time.time()
        grades, gnote = BS.grade(question, out["results"], GRADE_CMD, GRADE_TIMEOUT, GRADE_SKIP)
        grade_ms = int((time.time() - tg) * 1000)
        if gnote:
            out["notes"].append(gnote)
            out["results"] = out["results"][:n]
        else:
            n_in = len(out["results"])
            out["results"], dropped = BS.keep_graded(out["results"], grades, GRADE_KEEP)
            out["notes"].append(
                f"graded: kept {len(out['results'])} of the top {n_in} (grade {GRADE_KEEP} or more; "
                f"grade-{GRADE_KEEP} entries carry a shorter excerpt"
                + ("; 'not graded' entries were not sent to the grader)" if any(g is None for g in grades) else ")"))
    if not out["per_corpus"]:
        return json.dumps({"error": "no corpus could be searched", "notes": out["notes"]})
    roots = {"textbook": textbook_corpus_root(), "lecture": textbook_corpus_root(LECTURE_DB_PATH)}

    def describe(c):
        if c["corpus"] == "vault":
            return ""
        r = c["raw"]
        return books_meta.describe(r.get("meta") or {}) or lecture_meta.describe(r)

    text = _clean(BS.render(question, queries, out, roots=roots, excerpt_chars=excerpt_chars, describe=describe,
                            at_hit=bool(arguments.get("hit_excerpt", True))))
    _log(_search_logger, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tool": "broad_search", "query": question,
        "queries": queries, "n_requested": n, "n_returned": len(out["results"]),
        "n_candidates": out["n_candidates"], "n_units": out.get("n_units"), "n_terms": len(terms),
        "n_lexical": out.get("n_lexical"), "search_ms": out.get("search_ms"),
        "rerank_ms": out.get("rerank_ms"), "per_corpus": out["per_corpus"], "reranked": out["reranked"],
        "grade_ms": grade_ms,
        "notes": out["notes"], "rewrite_ms": rewrite_ms, "latency_ms": int((time.time() - t0) * 1000),
        "top_files": [r["file"] for r in out["results"][:5]]}, ctx)
    return text


def similar_rows(note_name: str, n: int, table, v_where: str | None = None,
                 v_scope: str = S.ALL, v_smap: dict | None = None) -> list[dict] | None:
    """vault_similar's result rows: the note's nearest notes by vector, fused (RRF)
    with its wiki-link graph neighbours. None when the note is not in the index.
    Each row says whether the vector list, the graph, or both found it."""
    # Find the note's first chunk
    note_rows = table.search().where(f"note = '{_escape_sql(note_name)}'").limit(1).to_pandas()
    if note_rows.empty:
        return None

    query_embedding = note_rows.iloc[0]["vector"]
    cand = max(n * 3, 40)
    sb = table.search(query_embedding).metric("cosine").limit(cand)
    if v_where:
        sb = sb.where(v_where, prefilter=True)
    results_df = sb.to_pandas()
    formatted = format_results(results_df, include_excerpt=True)

    # Semantic candidates (note -> dict), preserving order, source note dropped
    sem, sem_order = {}, []
    for r in formatted:
        note = r["note"]
        if note == note_name or note in sem:
            continue
        sem[note] = r
        sem_order.append(note)

    # Graph candidates via personalized PageRank over the wiki-link graph
    # (LinearRAG-style) — surfaces multi-hop related notes semantic misses.
    graph = get_graph()
    meta = graph.get("metadata", {})
    adjacency = graph.get("adjacency", {})
    ppr_order = [nn for nn, _ in related_notes(adjacency, note_name, top_k=cand)] \
        if note_name in adjacency else []
    ppr_order = [nn for nn in ppr_order
                 if S.folder_in_scope(_graph_folder(meta, nn), v_scope, v_smap)]
    sem_rank = {nn: i for i, nn in enumerate(sem_order, 1)}
    graph_rank = {nn: i for i, nn in enumerate(ppr_order, 1)}
    graph_cosine = _cosine_for_notes(
        table, query_embedding, [nn for nn in ppr_order if nn not in sem]
    )

    # Reciprocal-rank fusion of graph + semantic rankings
    RRF_K = 60
    fused = {}
    for rank, nn in enumerate(sem_order):
        fused[nn] = fused.get(nn, 0.0) + 1.0 / (RRF_K + rank)
    for rank, nn in enumerate(ppr_order):
        fused[nn] = fused.get(nn, 0.0) + 1.0 / (RRF_K + rank)

    deduped = []
    for nn in sorted(fused, key=lambda k: fused[k], reverse=True):
        d = sem.get(nn) or {
            "note": nn, "file": meta.get(nn, {}).get("file", ""),
            "folder": meta.get(nn, {}).get("folder", ""), "section": "", "excerpt": "",
            "similarity": graph_cosine.get(nn, 0.0),
        }
        d["fused"] = fused[nn]
        # Note-level ranks on each list (the fusion above is note-level too).
        for k in ("retrieved_by", "vector_rank", "graph_rank"):
            d.pop(k, None)
        d.update(leg_fields(
            vector_rank=sem_rank.get(nn),
            graph_rank=graph_rank.get(nn)))
        deduped.append(d)

    # Rerank applies path + recency on the fused score, then trim. The
    # fused score only ranks: it tops out near 0.03, so reporting it as
    # 'similarity' put a meaningless number in front of the model, and
    # broke the same field in the plugin's panel (issue #5).
    deduped = rerank(deduped, rank_key="fused")[:n]

    # Remove internal mtime field from output
    for r in deduped:
        r.pop("mtime", None)
        r.pop("raw_similarity", None)

    return deduped


def handle_tool_call(name: str, arguments: dict, context: dict | None = None) -> str:
    """Execute a tool and return the result as text.

    `context` says who is asking ({"caller": "mcp"|"chat"|..., "session_id": ...});
    it only goes into the search logs and never changes the results.
    """
    ctx = context or {}
    if VAULT_PATH is None and name in ("vault_search", "vault_related", "vault_similar"):
        return NO_VAULT_MESSAGE
    try:
        # Opened lazily, per tool. The textbook corpus lives in its own tables
        # (CHUNKS_TABLE / PARENTS_TABLE), so an install that indexes only
        # textbooks has no 'vault' table at all — opening it up front made every
        # textbook_search fail with "Table 'vault' was not found".
        # vault_search opens its own table (v1 or v2, see _vault_search), and
        # vault_related answers from the wiki-link graph alone, so neither is
        # listed here.
        table = None
        if name == "vault_similar":
            table = get_vault_chunks_table() if vault_v2_active() else None
            if table is None:
                if TABLE_NAME not in open_db().table_names():
                    return (
                        "No vault index found. Build one with "
                        "`python server/indexer.py` (v1) or "
                        "`python server/vault_indexer.py` (v2)."
                    )
                table = get_table()

        if name in ("vault_related", "vault_similar"):
            try:
                v_scope, v_smap, v_where = resolve_scope(arguments)
            except ScopeRefused as e:
                return str(e)

        if name == "vault_search":
            return _vault_search(arguments, ctx)

        elif name == "vault_related":
            note = arguments["note"]
            n = min(arguments.get("n_results", 12), 30)
            graph = get_graph()
            adjacency = graph.get("adjacency", {})
            if note not in adjacency:
                return f'No wiki-link graph entry for "{note}".'
            exclude_cowork = bool(arguments.get("exclude_cowork", True))
            ranked = related_notes(adjacency, note, top_k=n * 3)
            meta = graph.get("metadata", {})
            related = []
            for rn, sc in ranked:
                folder = meta.get(rn, {}).get("folder", "")
                file_path = meta.get(rn, {}).get("file", "") or rn
                if exclude_cowork and (_is_cowork_path(file_path) or _is_cowork_path(folder)):
                    continue
                if not S.folder_in_scope(folder, v_scope, v_smap):
                    continue
                related.append({"note": rn, "score": round(sc, 4), "folder": folder})
                if len(related) >= n:
                    break
            return _clean(format_related_markdown(related, note))

        elif name == "vault_similar":
            note_name = arguments["note_name"]
            n = min(arguments.get("n_results", 10), 30)

            deduped = similar_rows(note_name, n, table, v_where, v_scope, v_smap)
            if deduped is None:
                return json.dumps({"error": f"Note '{note_name}' not found in index"})

            return _clean(format_vault_markdown(
                deduped, note_name,
                include_excerpt=True,
                header="vault_similar",
            ))

        elif name == "vault_stats":
            stats = {}
            # A textbook-only install has no notes index; report what exists
            # rather than failing the whole call.
            db0 = open_db()
            if TABLE_NAME in db0.table_names():
                table = get_table()
                all_data = table.to_pandas()
                files = set(all_data["file"].unique())
                folders = all_data["folder"].value_counts().to_dict()
                stats["total_chunks"] = table.count_rows()
                stats["total_files"] = len(files)
                stats["chunks_by_folder"] = dict(sorted(folders.items(), key=lambda x: -x[1]))
            else:
                stats["vault_index"] = f"not built (no '{TABLE_NAME}' table)"

            # Include textbook stats if available (v2 schema: chunks + parents)
            db = open_textbook_db()
            if CHUNKS_TABLE in db.table_names():
                ch_table = db.open_table(CHUNKS_TABLE)
                ch_count = ch_table.count_rows()
                ch_books_df = ch_table.search().select(["book", "file"]).limit(10**9).to_pandas()
                ch_books = ch_books_df["book"].value_counts().to_dict()
                stats["textbook_chunks"] = ch_count
                stats["textbook_files"] = len(set(ch_books_df["file"].unique()))
                stats["textbook_books"] = dict(sorted(ch_books.items(), key=lambda x: -x[1]))
            if PARENTS_TABLE in db.table_names():
                p_table = db.open_table(PARENTS_TABLE)
                stats["textbook_parents"] = p_table.count_rows()

            # Vault v2 tables, and which index searches are actually reading.
            if VCHUNKS_TABLE in db.table_names():
                stats["vault_chunks_v2"] = db.open_table(VCHUNKS_TABLE).count_rows()
            if VPARENTS_TABLE in db.table_names():
                stats["vault_parents_v2"] = db.open_table(VPARENTS_TABLE).count_rows()
            stats["vault_v2_active"] = vault_v2_active()

            return _safe_json_dumps(stats, indent=2)

        elif name == "textbook_search":
            return _textbook_search_v2(arguments, ctx)

        elif name == "broad_search":
            return _broad_search(arguments, ctx)

        elif name == "lecture_search":
            if not lecture_enabled():
                return json.dumps({"error": f"lecture index not configured ({LECTURE_DB_PATH} missing)"})
            return _textbook_search_v2(arguments, ctx, corpus="lecture")

        else:
            return json.dumps({"error": f"Unknown tool: {name}"})

    except Exception as e:
        tb = traceback.format_exc()
        return json.dumps({"error": str(e), "traceback": tb})


def main():
    """MCP server main loop — reads JSON-RPC from stdin, writes to stdout."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=False)
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue

        method = msg.get("method")
        msg_id = msg.get("id")

        if method == "initialize":
            response = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "vault-search-mcp",
                        "version": "3.0.0",
                        "author": "P.W. Chen (drpwchen.com)",
                    },
                },
            }
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()

        elif method == "notifications/initialized":
            pass  # No response needed

        elif method == "tools/list":
            response = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": TOOLS},
            }
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()

        elif method == "tools/call":
            tool_name = msg["params"]["name"]
            arguments = msg["params"].get("arguments", {})
            result_text = handle_tool_call(tool_name, arguments)
            response = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": result_text}],
                },
            }
            sys.stdout.write(_safe_json_dumps(response) + "\n")
            sys.stdout.flush()

        elif method == "ping":
            response = {"jsonrpc": "2.0", "id": msg_id, "result": {}}
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()

        else:
            # Unknown method — return empty result
            if msg_id is not None:
                response = {"jsonrpc": "2.0", "id": msg_id, "result": {}}
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
