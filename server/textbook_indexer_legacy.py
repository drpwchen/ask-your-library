"""
DEPRECATED — legacy v2 textbook indexer. Use textbook_indexer.py instead.

Kept only so an existing v2 textbook index (textbook_chunks / textbook_parents
inside the vault's DB_PATH) can still be updated. New behaviour lands in
textbook_indexer.py (own database, page provenance, table units, full-text
index); nothing in server/ imports this module. The chunking it uses lives in
parent_child.py.

Reads all .md files under textbook-md/, builds a 2-tier index:
  - textbook_chunks: ~512-tok children, what we search by default
  - textbook_parents: subsection-sized (~1024 tok), returned for context
Both have L2-normalized vectors; cosine distance.

Usage:
    python textbook_indexer_legacy.py                          # full rebuild (drops & rebuilds)
    python textbook_indexer_legacy.py --incremental            # only changed files (mtime + hash)
    python textbook_indexer_legacy.py --book SomeBook_2e       # one book, preserves others
    python textbook_indexer_legacy.py --retry-failed           # retry status=pending error log entries
    python textbook_indexer_legacy.py --retry-permanent        # retry status=permanent (manual triage)
    python textbook_indexer_legacy.py --reset-error-status ID  # reset one entry to pending
"""

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone

import lancedb
import ollama
import pyarrow as pa

# Chunking machinery + shared constants (parent_child also sets
# TOKENIZERS_PARALLELISM before any tokenizer import).
from parent_child import (
    EMBEDDING_DIM,
    QUERY_TEMPLATE_NAME,
    QUERY_TEMPLATE_VERSION,
    OLLAMA_NUM_CTX,
    CHUNKING_VERSION,
    ALGORITHM_VERSION,
    PARENT_MAX_TOKENS,
    PARENT_MIN_TOKENS,
    CHILD_TARGET_TOKENS,
    CHILD_OVERLAP_TOKENS,
    TABLE_HARD_MAX_TOKENS,
    MIN_EMBED_TOKENS,
    BATCH_SIZE,
    PARENT_BATCH_SIZE,
    WATCHDOG_BASELINE_BATCHES,
    WATCHDOG_MULTIPLIER,
    WATCHDOG_TRIGGER_CONSECUTIVE,
    CHUNKS_TABLE,
    PARENTS_TABLE,
    now_iso,
    parse_md_pages_and_headings,
    build_parents,
    build_children_for_parent,
    _l2_normalize,
    LatencyWatchdog,
    upsert_error_log,
    compact_and_cleanup,
)

# Path / connection (resolved from environment / .env via config.py)
from config import (
    TEXTBOOK_PATH, DB_PATH, OLLAMA_HOST,
    TEXTBOOK_EMBEDDING_MODEL,
    TEXTBOOK_HASH_CACHE as HASH_CACHE_PATH,
    TEXTBOOK_ERROR_LOG as ERROR_LOG_PATH,
    TEXTBOOK_ERROR_ARCHIVE as ERROR_LOG_ARCHIVE_PATH,
    GPU_LEASE_PATH,
    GPU_LEASE_NAME_TEXTBOOK,
    GPU_LEASE_ACQUIRE_TIMEOUT,
    GPU_LEASE_MIN_HOLD,
    GPU_LEASE_QUEUE_DIR,
)
from gpu_lease_client import GpuLease, acquire_or_exit

# This run's turn at the GPU. A no-op unless VAULT_SEARCH_GPU_LEASE points at a
# lease script; see server/gpu_lease_client.py.
_LEASE = GpuLease(
    GPU_LEASE_NAME_TEXTBOOK,
    script=GPU_LEASE_PATH,
    queue_dir=GPU_LEASE_QUEUE_DIR,
    acquire_timeout=GPU_LEASE_ACQUIRE_TIMEOUT,
    min_hold_s=GPU_LEASE_MIN_HOLD,
)

# File-selection rules (which .md files of the corpus get indexed at all) live in
# their own module so they can be tested without importing lancedb/ollama.
from file_selection import (
    WHOLE_BOOK_FILES,
    select_md_files,
)

READY_MARKER_DIR = DB_PATH  # READY.{generation_id} marker lives beside the index
FLUSH_EVERY_FILES = 50
HASH_SAVE_EVERY_FILES = 100
# Version-bloat control. Each per-file delete()+add() creates a table version
# whose superseded data files persist until explicitly cleaned. Compacting only
# at the end of a run lets thousands accumulate mid-run (observed on a large
# corpus: 9300+ versions, ~123 GB of dead parquet). Prune periodically instead,
# with a wide window mid-run (readers are active) and a tighter one at the end.
PRUNE_EVERY_FILES = 2000
PRUNE_WINDOW_MID = timedelta(minutes=30)


# =============================================================================
# Schemas — symmetric provenance fields on chunks AND parents
# =============================================================================

CHUNKS_SCHEMA = pa.schema([
    pa.field("id", pa.utf8()),
    pa.field("vector", pa.list_(pa.float32(), EMBEDDING_DIM)),
    pa.field("text", pa.utf8()),
    pa.field("parent_id", pa.utf8()),
    pa.field("file", pa.utf8()),
    pa.field("book", pa.utf8()),
    pa.field("chapter", pa.utf8()),
    pa.field("section_path", pa.utf8()),
    pa.field("section_path_raw", pa.utf8()),
    pa.field("page_start", pa.int32()),
    pa.field("page_end", pa.int32()),
    pa.field("chunk_kind", pa.utf8()),
    pa.field("chunk_idx", pa.int32()),
    pa.field("n_siblings", pa.int32()),
    pa.field("token_count", pa.int32()),
    pa.field("heading_origin", pa.utf8()),
    pa.field("figure_ids", pa.list_(pa.utf8())),
    pa.field("has_figure_ref", pa.bool_()),
    pa.field("chunking_version", pa.utf8()),
    pa.field("embedding_model", pa.utf8()),
    pa.field("query_template_version", pa.utf8()),
    pa.field("indexing_signature", pa.utf8()),
    pa.field("mtime", pa.float64()),
])

PARENTS_SCHEMA = pa.schema([
    pa.field("parent_id", pa.utf8()),
    pa.field("vector", pa.list_(pa.float32(), EMBEDDING_DIM)),
    pa.field("text", pa.utf8()),
    pa.field("file", pa.utf8()),
    pa.field("book", pa.utf8()),
    pa.field("chapter", pa.utf8()),
    pa.field("section_path", pa.utf8()),
    pa.field("section_path_raw", pa.utf8()),
    pa.field("page_start", pa.int32()),
    pa.field("page_end", pa.int32()),
    pa.field("token_count", pa.int32()),
    pa.field("heading_origin", pa.utf8()),
    pa.field("figure_ids", pa.list_(pa.utf8())),
    pa.field("has_figure_ref", pa.bool_()),
    pa.field("chunking_version", pa.utf8()),
    pa.field("embedding_model", pa.utf8()),
    pa.field("query_template_version", pa.utf8()),
    pa.field("indexing_signature", pa.utf8()),
    pa.field("mtime", pa.float64()),
])


# =============================================================================
# Helpers
# =============================================================================

def file_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()


def _signature_parts() -> list[str]:
    """The settings that actually determine what is stored in the tables."""
    return [
        ALGORITHM_VERSION,
        CHUNKING_VERSION,
        TEXTBOOK_EMBEDDING_MODEL,
        f"CHILD_TARGET={CHILD_TARGET_TOKENS}",
        f"CHILD_OVERLAP={CHILD_OVERLAP_TOKENS}",
        f"PARENT_MAX={PARENT_MAX_TOKENS}",
        f"PARENT_MIN={PARENT_MIN_TOKENS}",
        f"TABLE_MAX={TABLE_HARD_MAX_TOKENS}",
        f"MIN_EMBED={MIN_EMBED_TOKENS}",
    ]


def compute_indexing_signature() -> str:
    """Fingerprint of the settings the stored vectors depend on.

    A mismatch means the corpus on disk was built under different rules and has
    to be rebuilt, so everything in here must be something that actually changes
    what gets written. The query prefix is deliberately NOT in here: documents
    are embedded without it (see embed_texts), so changing it changes queries
    only — a "rebuild" would re-emit byte-identical vectors. It used to be part
    of this payload, which turned a harmless prefix edit into a hard stop on the
    next incremental run. It is recorded in the search log instead.
    """
    return hashlib.sha256("|".join(_signature_parts()).encode()).hexdigest()[:16]


def legacy_indexing_signature() -> str:
    """The pre-2.9.0 signature, which included the query template name.

    Kept so a corpus built by an older version is recognized as compatible
    instead of demanding a pointless full rebuild on first run after upgrading.
    Reproduces the old payload exactly: the bare template NAME, not the
    name+hash identifier that goes to the logs today.
    """
    parts = _signature_parts()
    parts.insert(3, QUERY_TEMPLATE_NAME)  # sat right after the model name
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def compatible_signatures() -> set[str]:
    """Signatures an existing corpus may legitimately carry."""
    return {compute_indexing_signature(), legacy_indexing_signature()}


def embed_texts(
    texts: list[str],
    client: ollama.Client,
    error_log: dict,
    chunk_meta: list[dict],
    watchdog: LatencyWatchdog,
) -> list[list[float] | None]:
    """Embed a batch. Returns list of L2-normalized vectors (or None for failures).
    Failed entries logged via upsert_error_log; caller skips them."""
    t0 = time.time()
    last_err = None
    embs = None
    # Retry with backoff: under sustained load the Ollama model runner can
    # intermittently crash/restart, giving a brief window of connection-refused
    # that fails the whole batch. Riding it out converges to 0 failures.
    for attempt in range(4):
        try:
            r = client.embed(
                model=TEXTBOOK_EMBEDDING_MODEL,
                input=texts,
                options={"num_ctx": OLLAMA_NUM_CTX},
            )
            embs = r["embeddings"]
            dt = time.time() - t0
            watchdog.observe(dt)
            break
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(3 * (attempt + 1))  # 3s, 6s, 9s — let runner reload
    if embs is None:
        # All retries exhausted — log each, return Nones
        for meta in chunk_meta:
            upsert_error_log(error_log, meta, "batch_failure", str(last_err))
        return [None] * len(texts)

    out: list[list[float] | None] = []
    for emb, meta in zip(embs, chunk_meta):
        if any(math.isnan(v) for v in emb):
            upsert_error_log(error_log, meta, "NaN", "embedding contained NaN values")
            out.append(None)
        else:
            out.append(_l2_normalize(emb))
    return out


# =============================================================================
# Error log lifecycle
# =============================================================================

def load_error_log() -> dict:
    if ERROR_LOG_PATH.exists():
        try:
            return json.loads(ERROR_LOG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_error_log(log: dict):
    ERROR_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ERROR_LOG_PATH.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")


def mark_error_fixed(log: dict, meta: dict):
    eid = f"{meta.get('file','?')}:{meta.get('parent_id','?')}:{meta.get('chunk_idx','?')}"
    if eid in log:
        log[eid]["status"] = "fixed"
        log[eid]["last_seen"] = now_iso()


def archive_old_fixed_entries(log: dict, days: int = 30):
    """Move status=fixed entries older than `days` to the archive file."""
    if not log:
        return log
    cutoff = datetime.now(timezone.utc).timestamp() - days * 86400
    archive: dict = {}
    if ERROR_LOG_ARCHIVE_PATH.exists():
        try:
            archive = json.loads(ERROR_LOG_ARCHIVE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    keep: dict = {}
    moved = 0
    for eid, e in log.items():
        if e.get("status") == "fixed":
            try:
                ts = datetime.fromisoformat(e.get("last_seen", "").replace("Z", "+00:00")).timestamp()
            except Exception:
                ts = 0
            if ts < cutoff:
                archive[eid] = e
                moved += 1
                continue
        keep[eid] = e
    if moved:
        ERROR_LOG_ARCHIVE_PATH.write_text(
            json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[errors] archived {moved} fixed entries", flush=True)
    return keep


# =============================================================================
# Hash cache (file-level)
# =============================================================================

def load_hash_cache() -> dict:
    if HASH_CACHE_PATH.exists():
        try:
            return json.loads(HASH_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_hash_cache(cache: dict):
    HASH_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    HASH_CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


# =============================================================================
# Main indexer
# =============================================================================

def get_or_create_table(db, name: str, schema: pa.Schema):
    if name in db.table_names():
        return db.open_table(name)
    return db.create_table(name, schema=schema, mode="overwrite")


def write_ready_marker(generation_id: str):
    """Atomic READY marker for parent_map cache invalidation."""
    READY_MARKER_DIR.mkdir(parents=True, exist_ok=True)
    # Clean up old READY markers
    for old in READY_MARKER_DIR.glob("READY.*"):
        try:
            old.unlink()
        except Exception:
            pass
    marker = READY_MARKER_DIR / f"READY.{generation_id}"
    marker.write_text(now_iso(), encoding="utf-8")
    print(f"[ok] READY marker written: {marker.name}", flush=True)


def orphan_cleanup(chunks_table, parents_table, current_files: set[str]):
    """Remove rows whose `file` no longer exists on disk. Batch + compact."""
    deleted_total = 0
    for table, label in [(chunks_table, "chunks"), (parents_table, "parents")]:
        try:
            df = table.to_pandas(columns=["file"]) if hasattr(table, "to_pandas") else None
        except Exception:
            df = None
        # Get distinct files via search().select() for robustness
        try:
            df = table.search().select(["file"]).limit(10**9).to_pandas()
        except Exception as e:
            print(f"[orphan] could not enumerate {label}: {e}", flush=True)
            continue
        if df is None or df.empty:
            continue
        existing_files = set(df["file"].unique())
        gone = existing_files - current_files
        if gone:
            quoted = ", ".join("'" + f.replace("'", "''") + "'" for f in gone)
            try:
                table.delete(f"file IN ({quoted})")
                deleted_total += len(gone)
                print(f"[orphan] deleted {len(gone)} orphan files from {label}", flush=True)
            except Exception as e:
                print(f"[orphan] delete failed in {label}: {e}", flush=True)
    if deleted_total > 0:
        for table in (chunks_table, parents_table):
            compact_and_cleanup(table)


def index_textbooks(
    incremental: bool = False,
    book_filter: str | None = None,
    force: bool = False,
):
    """Main entry point. Builds parents + children, embeds, writes to LanceDB."""
    print(f"[start] textbook_indexer_legacy (v2) — {now_iso()}", flush=True)
    print(f"  incremental={incremental} book_filter={book_filter} force={force}", flush=True)

    # A v3 database (textbook_indexer.py) has a different schema and
    # provenance; v2 rows in it would corrupt it silently.
    if (DB_PATH / "_v3_state").is_dir() or (DB_PATH / "_vault_state").is_dir():
        raise SystemExit(f"[refuse] {DB_PATH} is a v3 database — index it with "
                         f"textbook_indexer.py, not the legacy v2 textbook_indexer_legacy.py")
    db = lancedb.connect(str(DB_PATH))
    chunks_table = get_or_create_table(db, CHUNKS_TABLE, CHUNKS_SCHEMA)
    parents_table = get_or_create_table(db, PARENTS_TABLE, PARENTS_SCHEMA)

    sig = compute_indexing_signature()
    print(f"  indexing_signature={sig}", flush=True)

    # Check existing corpus signature
    if incremental and not force:
        try:
            sample = chunks_table.search().select(["indexing_signature"]).limit(1).to_pandas()
            if not sample.empty:
                old_sig = sample["indexing_signature"].iloc[0]
                if old_sig == legacy_indexing_signature() and old_sig != sig:
                    print(
                        f"[migrate] corpus carries the pre-2.9.0 signature ({old_sig}); "
                        f"the settings behind it are unchanged, so it stays valid. "
                        f"New rows are stamped {sig}.",
                        flush=True,
                    )
                elif old_sig not in compatible_signatures():
                    print(
                        f"[WARN] indexing_signature mismatch (old={old_sig}, new={sig}). "
                        f"Re-run without --incremental for full rebuild, "
                        f"or pass --force to overlay (NOT recommended).",
                        flush=True,
                    )
                    sys.exit(2)
        except Exception:
            pass

    # Find files
    if book_filter:
        book_dir = TEXTBOOK_PATH / book_filter
        if not book_dir.exists():
            print(f"[ERR] Book dir not found: {book_dir}", flush=True)
            sys.exit(1)
        all_md = list(book_dir.rglob("*.md"))
    else:
        all_md = list(TEXTBOOK_PATH.rglob("*.md"))
    md_files, selection_notes = select_md_files(all_md)
    print(f"  found {len(md_files)} md files", flush=True)
    if selection_notes["whole_book_skipped"]:
        print(
            f"  [skip] {selection_notes['whole_book_skipped']} whole-book file(s) "
            f"({', '.join(sorted(WHOLE_BOOK_FILES))}) skipped — chapter siblings "
            f"cover the same pages. Set VAULT_SEARCH_TEXTBOOK_WHOLE_BOOK_FILES= "
            f"to index them anyway.",
            flush=True,
        )
    for parent in selection_notes["guard_kept"]:
        print(
            f"  [WARN] VAULT_SEARCH_TEXTBOOK_SKIP_FILES would leave "
            f"{parent} with nothing to index — keeping its files rather than "
            f"dropping the book.",
            flush=True,
        )

    # Orphan cleanup (only on full / no-book run)
    if not book_filter:
        current_files_rel = {
            str(f.relative_to(TEXTBOOK_PATH)).replace("\\", "/") for f in md_files
        }
        orphan_cleanup(chunks_table, parents_table, current_files_rel)

    # Hash cache (load if incremental or book_filter; otherwise start fresh)
    hash_cache = load_hash_cache() if (incremental or book_filter) else {}
    error_log = load_error_log()
    error_log = archive_old_fixed_entries(error_log)
    save_error_log(error_log)

    # If --book, delete existing rows for that book first (preserves others)
    if book_filter:
        try:
            chunks_table.delete(f"book = '{book_filter}'")
            parents_table.delete(f"book = '{book_filter}'")
            print(f"[book] cleared existing rows for book='{book_filter}'", flush=True)
        except Exception as e:
            print(f"[WARN] could not clear existing rows for {book_filter}: {e}", flush=True)

    client = ollama.Client(host=OLLAMA_HOST)
    watchdog = LatencyWatchdog(WATCHDOG_BASELINE_BATCHES, WATCHDOG_MULTIPLIER, WATCHDOG_TRIGGER_CONSECUTIVE)

    pending_chunk_records: list[dict] = []
    pending_parent_records: list[dict] = []
    files_processed = 0
    files_skipped = 0
    chunks_total = 0
    parents_total = 0
    embed_failed = 0
    skipped_short = 0
    t_start = time.time()

    # === Producer thread does file I/O + chunking + tokenizer work in parallel ===
    # Main thread does GPU embed + LanceDB writes. The two pipeline naturally
    # because Ollama HTTP and LanceDB I/O release the GIL.
    import queue as _queue
    import threading as _threading

    work_queue: _queue.Queue = _queue.Queue(maxsize=4)  # buffer 4 chunked files ahead
    _SENTINEL = object()
    _producer_error: list = []

    def _produce():
        try:
            local_skipped_short = 0
            for md_file in md_files:
                rel_path = str(md_file.relative_to(TEXTBOOK_PATH)).replace("\\", "/")
                try:
                    content = md_file.read_text(encoding="utf-8", errors="replace")
                except Exception as e:
                    work_queue.put(("read_error", rel_path, str(e)))
                    continue
                h = file_hash(content)
                # --book has just deleted every row of that book, so a hash hit
                # must NOT skip the file: that used to leave the book with no
                # rows at all (post_convert's backfill took exactly this path).
                if incremental and not book_filter and hash_cache.get(rel_path) == h and not force:
                    work_queue.put(("skip_cached", rel_path))
                    continue
                book = rel_path.split("/")[0] if "/" in rel_path else "misc"
                parsed = parse_md_pages_and_headings(content)
                chapter = parsed["first_h1"] or md_file.stem.replace("_", " ")
                file_mtime = md_file.stat().st_mtime
                parents = build_parents(
                    parsed["lines"], parsed["headings"], book, rel_path, chapter, file_mtime
                )
                if not parents:
                    work_queue.put(("empty", rel_path, h))
                    continue
                all_children = []
                for p in parents:
                    all_children.extend(build_children_for_parent(p))
                kept_children = []
                short_here = 0
                for c in all_children:
                    if c["token_count"] < MIN_EMBED_TOKENS:
                        short_here += 1
                        continue
                    kept_children.append(c)
                parent_embed_texts = []
                for p in parents:
                    heading_prefix = f"[{p['book']} — {p['chapter']}"
                    if p["section_path"]:
                        heading_prefix += f" > {p['section_path']}"
                    heading_prefix += "]\n"
                    parent_embed_texts.append(heading_prefix + p["text"])
                work_queue.put((
                    "ok", rel_path, h, parents, kept_children, parent_embed_texts, short_here
                ))
        except Exception as e:
            _producer_error.append(e)
        finally:
            work_queue.put(_SENTINEL)

    producer_thread = _threading.Thread(target=_produce, daemon=True)
    producer_thread.start()

    # Cross-file batch accumulators (Phase 2 optimization).
    # We collect parents and children from multiple files until the buffer hits
    # BATCH_SIZE / PARENT_BATCH_SIZE, then send one big batch to Ollama.
    # This saturates the GPU (batch=300 children gives ~120 texts/s vs ~10/s
    # for tiny per-file batches).
    # Each pending entry tracks its source file so we can mark file-level
    # success/failure after all the file's entities are embedded.
    pending_parents: list[tuple[str, dict, str]] = []  # (rel_path, parent_dict, embed_text)
    pending_children: list[tuple[str, dict]] = []  # (rel_path, child_dict)
    # Per-file accounting: counts of expected vs successful entities
    file_state: dict[str, dict] = {}  # rel_path → {h, expected_p, expected_c, ok_p, ok_c, failed}

    def _flush_parents():
        if not pending_parents:
            return
        nonlocal embed_failed, parents_total
        batch_meta = [
            {"file": rp, "parent_id": p["parent_id"], "chunk_idx": -1, "text": p["text"]}
            for rp, p, _ in pending_parents
        ]
        texts = [t for _, _, t in pending_parents]
        embs = embed_texts(texts, client, error_log, batch_meta, watchdog)
        for (rp, p, _), emb in zip(pending_parents, embs):
            st = file_state[rp]
            st["done_p"] += 1
            if emb is None:
                embed_failed += 1
                st["failed"] = True
                continue
            pending_parent_records.append({
                "parent_id": p["parent_id"], "vector": emb, "text": p["text"],
                "file": p["file"], "book": p["book"], "chapter": p["chapter"],
                "section_path": p["section_path"], "section_path_raw": p["section_path_raw"],
                "page_start": p["page_start"], "page_end": p["page_end"],
                "token_count": p["token_count"], "heading_origin": p["heading_origin"],
                "figure_ids": p["figure_ids"], "has_figure_ref": p["has_figure_ref"],
                "chunking_version": CHUNKING_VERSION,
                "embedding_model": TEXTBOOK_EMBEDDING_MODEL,
                "query_template_version": QUERY_TEMPLATE_VERSION,
                "indexing_signature": sig, "mtime": p["mtime"],
            })
            st["ok_p"] += 1
            parents_total += 1
            mark_error_fixed(error_log, {"file": p["file"], "parent_id": p["parent_id"], "chunk_idx": -1})
        pending_parents.clear()

    def _flush_children():
        if not pending_children:
            return
        nonlocal embed_failed, chunks_total
        batch_meta = [
            {"file": rp, "parent_id": c["parent_id"], "chunk_idx": c["chunk_idx"], "text": c["text"]}
            for rp, c in pending_children
        ]
        texts = [c["text"] for _, c in pending_children]
        embs = embed_texts(texts, client, error_log, batch_meta, watchdog)
        for (rp, c), emb in zip(pending_children, embs):
            st = file_state[rp]
            st["done_c"] += 1
            if emb is None:
                embed_failed += 1
                st["failed"] = True
                continue
            cid = hashlib.md5(f"{c['file']}|{c['parent_id']}|{c['chunk_idx']}".encode("utf-8")).hexdigest()
            pending_chunk_records.append({
                "id": cid, "vector": emb, "text": c["text"],
                "parent_id": c["parent_id"], "file": c["file"],
                "book": c["book"], "chapter": c["chapter"],
                "section_path": c["section_path"], "section_path_raw": c["section_path_raw"],
                "page_start": c["page_start"], "page_end": c["page_end"],
                "chunk_kind": c["chunk_kind"], "chunk_idx": c["chunk_idx"],
                "n_siblings": c["n_siblings"], "token_count": c["token_count"],
                "heading_origin": c["heading_origin"],
                "figure_ids": c["figure_ids"], "has_figure_ref": c["has_figure_ref"],
                "chunking_version": CHUNKING_VERSION,
                "embedding_model": TEXTBOOK_EMBEDDING_MODEL,
                "query_template_version": QUERY_TEMPLATE_VERSION,
                "indexing_signature": sig, "mtime": c["mtime"],
            })
            st["ok_c"] += 1
            chunks_total += 1
            mark_error_fixed(error_log, {"file": c["file"], "parent_id": c["parent_id"], "chunk_idx": c["chunk_idx"]})
        pending_children.clear()

    def _finalize_completed_files():
        """For files whose all parents+children are accounted for (ok or failed),
        update hash cache if no failures and remove from state tracker."""
        done = []
        for rp, st in file_state.items():
            if st["done_p"] >= st["expected_p"] and st["done_c"] >= st["expected_c"]:
                if not st["failed"]:
                    hash_cache[rp] = st["h"]
                done.append(rp)
        for rp in done:
            del file_state[rp]

    # Main thread consumer loop
    while True:
        item = work_queue.get()
        if item is _SENTINEL:
            break
        kind = item[0]
        if kind == "read_error":
            print(f"  [SKIP] read error: {item[1]}: {item[2]}", flush=True)
            files_skipped += 1
            continue
        if kind == "skip_cached":
            files_skipped += 1
            continue
        if kind == "empty":
            rel_path, h = item[1], item[2]
            files_processed += 1
            hash_cache[rel_path] = h
            continue
        # kind == "ok"
        _, rel_path, h, parents, kept_children, parent_embed_texts, short_here = item
        skipped_short += short_here

        # Delete prior rows for this file (idempotent re-index)
        try:
            esc = rel_path.replace("'", "''")
            chunks_table.delete(f"file = '{esc}'")
            parents_table.delete(f"file = '{esc}'")
        except Exception:
            pass

        # Register file in state tracker
        file_state[rel_path] = {
            "h": h,
            "expected_p": len(parents),
            "expected_c": len(kept_children),
            "ok_p": 0, "ok_c": 0,
            "done_p": 0, "done_c": 0,
            "failed": False,
        }

        # Accumulate into cross-file batches
        for p, embed_text in zip(parents, parent_embed_texts):
            pending_parents.append((rel_path, p, embed_text))
            if len(pending_parents) >= PARENT_BATCH_SIZE:
                _flush_parents()
        for c in kept_children:
            pending_children.append((rel_path, c))
            if len(pending_children) >= BATCH_SIZE:
                _flush_children()

        files_processed += 1

        # Periodic table flush + cache save (NOTE: this is DB-write flush,
        # different from the embed-batch flush above)
        if files_processed % FLUSH_EVERY_FILES == 0:
            # Force embed flush so pending records are complete
            _flush_parents()
            _flush_children()
            _finalize_completed_files()
            if pending_chunk_records:
                chunks_table.add(pending_chunk_records)
                pending_chunk_records = []
            if pending_parent_records:
                parents_table.add(pending_parent_records)
                pending_parent_records = []
            elapsed = time.time() - t_start
            rate = files_processed / max(elapsed, 0.01)
            eta = (len(md_files) - files_processed) / max(rate, 0.001)
            print(
                f"  [{files_processed}/{len(md_files)}] "
                f"chunks={chunks_total} parents={parents_total} "
                f"failed={embed_failed} short={skipped_short} "
                f"rate={rate:.2f} files/s eta={eta/60:.0f} min",
                flush=True,
            )
            # A run can hold the lease for many hours; without this a stale-lease
            # reaper would evict us mid-run and let another job collide with the
            # embedder.
            _LEASE.heartbeat()
        if files_processed % HASH_SAVE_EVERY_FILES == 0:
            save_hash_cache(hash_cache)
            save_error_log(error_log)

        # Periodic version pruning — bounds the version count (and the dead files
        # behind it) DURING a long run instead of only at the end.
        if files_processed % PRUNE_EVERY_FILES == 0:
            compact_and_cleanup(chunks_table, CHUNKS_TABLE, PRUNE_WINDOW_MID)
            compact_and_cleanup(parents_table, PARENTS_TABLE, PRUNE_WINDOW_MID)

        # Cooperative yield — checked once per file (the check itself is cheap).
        # Short per-file jobs queued behind this hours-long run would otherwise
        # wait for all of it. Flush EVERYTHING first: after the yield another
        # process owns the card.
        if _LEASE.yield_wanted():
            _flush_parents()
            _flush_children()
            _finalize_completed_files()
            if pending_chunk_records:
                chunks_table.add(pending_chunk_records)
                pending_chunk_records = []
            if pending_parent_records:
                parents_table.add(pending_parent_records)
                pending_parent_records = []
            save_hash_cache(hash_cache)
            save_error_log(error_log)
            _LEASE.yield_now(unload_model=TEXTBOOK_EMBEDDING_MODEL)

    # Final embed flush
    _flush_parents()
    _flush_children()
    _finalize_completed_files()

    # Wait for producer thread (it sent sentinel = it's done iterating)
    producer_thread.join(timeout=5)
    if _producer_error:
        print(f"[ERR] producer thread error: {_producer_error[0]}", flush=True)

    # Final flush
    if pending_chunk_records:
        chunks_table.add(pending_chunk_records)
    if pending_parent_records:
        parents_table.add(pending_parent_records)

    save_hash_cache(hash_cache)
    save_error_log(error_log)

    # Compact for retrieval performance + purge old versions (disk growth)
    compact_and_cleanup(chunks_table, CHUNKS_TABLE)
    compact_and_cleanup(parents_table, PARENTS_TABLE)

    # READY marker
    generation_id = sig + "_" + str(int(time.time()))
    write_ready_marker(generation_id)

    elapsed = time.time() - t_start
    print(f"\n[done] in {elapsed/60:.1f} min", flush=True)
    print(f"  Files: {files_processed} processed, {files_skipped} skipped", flush=True)
    print(f"  Chunks: {chunks_total} | Parents: {parents_total}", flush=True)
    print(f"  Embed failures: {embed_failed} (see {ERROR_LOG_PATH})", flush=True)
    print(f"  Skipped (< MIN_EMBED_TOKENS): {skipped_short}", flush=True)
    if embed_failed > 0:
        # These are REAL dropped chunks (not in the table), almost always shared-GPU
        # contention crashing the Ollama runner. Re-run with the GPU free to recover them:
        # incremental skips finished files and reprocesses only the ones that had failures.
        print(f"  ⚠ {embed_failed} chunks were dropped (NOT indexed) — usually shared-GPU contention.", flush=True)
        print("    Recover: make sure nothing else is using the GPU, then re-run "
              "`textbook_indexer.py --incremental`.", flush=True)


# =============================================================================
# Retry / reset CLI commands
# =============================================================================

def cmd_retry(status_filter: str):
    """Retry entries with given status."""
    error_log = load_error_log()
    pending_ids = [eid for eid, e in error_log.items() if e.get("status") == status_filter]
    print(f"[retry] {len(pending_ids)} entries with status={status_filter}", flush=True)
    if not pending_ids:
        return
    print(f"[retry] not yet fully implemented — entries listed below for manual review:")
    for eid in pending_ids[:20]:
        e = error_log[eid]
        print(f"  {eid}: retry_count={e.get('retry_count')} {e.get('error_type')} {e.get('text_preview','')[:80]}")


def cmd_reset(eid: str):
    error_log = load_error_log()
    if eid in error_log:
        error_log[eid]["status"] = "pending"
        error_log[eid]["retry_count"] = 0
        save_error_log(error_log)
        print(f"[reset] {eid} → status=pending", flush=True)
    else:
        print(f"[reset] entry not found: {eid}", flush=True)


# =============================================================================
# CLI
# =============================================================================

def main():
    p = argparse.ArgumentParser(description="Textbook indexer v2 (parent-child + Qwen3)")
    p.add_argument("--incremental", action="store_true", help="Only changed files (mtime + hash)")
    p.add_argument("--book", help="Filter to one book folder (preserves others)")
    p.add_argument("--force", action="store_true", help="Bypass signature check")
    p.add_argument("--retry-failed", action="store_true", help="Retry status=pending entries")
    p.add_argument("--retry-permanent", action="store_true", help="Retry status=permanent entries")
    p.add_argument("--reset-error-status", metavar="ID", help="Reset one error entry to pending")
    p.add_argument("--no-gpu-lease", action="store_true",
                   help="Skip the GPU lease entirely (DANGEROUS: another GPU job can then "
                        "collide with the embedder and silently drop chunks; only for "
                        "machines with no lease script configured)")
    args = p.parse_args()

    if args.retry_failed:
        cmd_retry("pending")
    elif args.retry_permanent:
        cmd_retry("permanent")
    elif args.reset_error_status:
        cmd_reset(args.reset_error_status)
    else:
        # The indexer is an ordinary lease taker: ALWAYS acquire before touching
        # the GPU, and refuse to run if the lease cannot be had. (The older
        # "acquire only if another job is RUNNING" check made it a squatter
        # whenever it started in the gap right after another job released, and
        # the old "failed (continuing)" fallback ran it unregistered on timeout.
        # Both starve whatever is queued.) With no lease script configured this
        # is a no-op and indexing simply runs.
        if not args.no_gpu_lease:
            acquire_or_exit(_LEASE)
        try:
            index_textbooks(
                incremental=args.incremental,
                book_filter=args.book,
                force=args.force,
            )
        finally:
            if _LEASE.held:
                ok, out = _LEASE.release()
                print(f"[gpu-lease] release: {'ok' if ok else 'FAILED — check the lease script'} "
                      f"{out.strip()[-160:]}", flush=True)


if __name__ == "__main__":
    main()
