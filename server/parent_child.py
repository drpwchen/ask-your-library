"""
Parent-child chunking library (Qwen3 tokens) shared by the vault indexer,
the textbook search and the legacy textbook indexer.

- `parse_md_pages_and_headings` / `build_parents` / `build_children_for_parent`:
  subsection-sized parents, ~512-token children with overlap. `vault_indexer.py`
  chunks every note with these.
- Embedding resilience: `LatencyWatchdog`, `upsert_error_log`, `_l2_normalize`,
  `compact_and_cleanup`.
- The textbook index's query-side constants (`TEXTBOOK_QUERY_PREFIX`,
  `QUERY_TEMPLATE_VERSION`, `CHUNKS_TABLE`, `PARENTS_TABLE`) and the tokenizer
  (`get_tokenizer`, `tok_len`) the search and `textbook_indexer.py` use.

The constants below are pinned in code; changing a chunking one changes the
indexing signature of every index built with this library.

Moved here verbatim from the former textbook_indexer.py (now
textbook_indexer_legacy.py, the deprecated v2 textbook CLI).
"""

import os
# CRITICAL: must be set BEFORE any tokenizers/transformers import to prevent
# Fast tokenizer + Python multi-thread deadlock during long indexing runs.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import hashlib
import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone

from config import template_version

# Model
EMBEDDING_DIM = 1024
# Instruction prefix prepended to every QUERY before embedding (Qwen3 instruct
# format). Customize for your domain (the default is generic). Documents are
# embedded WITHOUT it — see compute_indexing_signature() for why that matters.
TEXTBOOK_QUERY_PREFIX = os.environ.get(
    "VAULT_SEARCH_TEXTBOOK_QUERY_PREFIX",
    "Instruct: Given a query, retrieve the most relevant reference passages.\nQuery: ",
)
QUERY_TEMPLATE_NAME = os.environ.get("VAULT_SEARCH_TEXTBOOK_TEMPLATE_VERSION", "qwen3-generic-v1")
# Name + a hash of the prefix itself, so the logged identifier cannot name one
# template while a different prefix is in use.
QUERY_TEMPLATE_VERSION = template_version(QUERY_TEMPLATE_NAME, TEXTBOOK_QUERY_PREFIX)
OLLAMA_NUM_CTX = 4096  # explicit; default 2048 silently truncates parents > 2K

# Versions
CHUNKING_VERSION = "v2.1"
ALGORITHM_VERSION = "v2.0.0"  # bump on chunking-logic code changes (regex/abbrev/etc)

# Chunking thresholds (Qwen3 tokens)
PARENT_MAX_TOKENS = 1800  # 200-tok safety margin below Ollama internal handling
PARENT_MIN_TOKENS = 100
CHILD_TARGET_TOKENS = 512
CHILD_OVERLAP_TOKENS = 75
CHILD_MIN_CHARS = 200
TABLE_HARD_MAX_TOKENS = 3000
MIN_EMBED_TOKENS = 20  # below this, skip (OCR garbage, ToC fragments)

# Indexing
BATCH_SIZE = 64  # reduced 300→64 (2026-06-05): on the 8GB GPU under sustained
                 # load, 300-input batches (esp. books with large table chunks)
                 # crash the Ollama model runner → connection-refused → whole
                 # batch fails (~30% loss, deterministic on big-chunk books even
                 # with retry). 64 = 0 failures. Bump back up only if you verify
                 # row count == reported Chunks afterwards.
PARENT_BATCH_SIZE = 64  # same rationale as BATCH_SIZE
PRUNE_WINDOW_FINAL = timedelta(minutes=5)

# Latency watchdog (Gemini r6 #4)
# Tuning history:
#   v1: 10×/3  — too aggressive (Kirshblum false-aborted)
#   v2: 20×/5  — better, but full reindex aborted at 24% on long-parent batches
#   v3: 30×/7  — current. Long-parent batches measured 5-6× normal under load.
#                Need to tolerate >6× while still catching sustained CPU fallback.
WATCHDOG_BASELINE_BATCHES = 10  # bigger sample → baseline less skewed by short-text early batches
WATCHDOG_MULTIPLIER = 30
WATCHDOG_TRIGGER_CONSECUTIVE = 7


class WatchdogAbort(BaseException):
    """Special exception type — bypasses normal `except Exception` so abort is hard."""
    pass

# English abbreviation set for sentence-end heuristic (best-effort, not exhaustive —
# overlap is the real safety net)
ENGLISH_ABBREVS = {
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Jr.", "Sr.",
    "e.g.", "i.e.", "et al.", "etc.", "vs.", "approx.",
    "Fig.", "Eq.", "No.", "Vol.", "Ch.", "p.", "pp.",
    "cm.", "mm.", "kg.", "mg.", "mL.", "mmHg.",
    "7e.", "6e.", "5e.", "4e.",
}

CHUNKS_TABLE = "textbook_chunks"
PARENTS_TABLE = "textbook_parents"


# =============================================================================
# Tokenizer (lazy global; fast Rust backend)
# =============================================================================

_tokenizer = None
TOKENIZER_REPO = "Qwen/Qwen3-Embedding-0.6B"


class _FastTokenizer:
    """Adapter over `tokenizers.Tokenizer` with the AutoTokenizer call shape the
    rest of this codebase uses (`encode` -> list[int], `decode` -> str).

    transformers drags torch in on import: +371 MB of private bytes for what is
    pure Rust tokenization. The `tokenizers` backend costs ~58 MB and never
    imports torch. Equivalence verified before the swap on 300 real parent texts
    plus empty / whitespace / CJK / emoji / 5000-char inputs: identical ids and
    identical decode output, zero mismatches. Do not "simplify" this back to
    AutoTokenizer.
    """

    def __init__(self, backend):
        self._backend = backend

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._backend.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return self._backend.decode(list(ids), skip_special_tokens=skip_special_tokens)


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        from tokenizers import Tokenizer
        cached = None
        try:
            from huggingface_hub import try_to_load_from_cache
            hit = try_to_load_from_cache(TOKENIZER_REPO, "tokenizer.json")
            cached = hit if isinstance(hit, str) else None
        except Exception:
            cached = None
        # Prefer the local HF cache so an offline box still starts.
        backend = (
            Tokenizer.from_file(cached) if cached
            else Tokenizer.from_pretrained(TOKENIZER_REPO)
        )
        _tokenizer = _FastTokenizer(backend)
    return _tokenizer


def tok_len(text: str) -> int:
    """Qwen3 token count for canonical thresholds (NOT char-based)."""
    return len(get_tokenizer().encode(text, add_special_tokens=False))


def normalize_section_path(s: str) -> str:
    """NFKC + collapse whitespace + strip. Preserves case."""
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Figure ID regexes
_FIG_REF_PATTERNS = [
    re.compile(r"<!--\s*REF:\s*(?:Fig(?:ure)?\.?\s*\d+[-\.]\d+\w?)", re.IGNORECASE),
    re.compile(r"\b(?:Fig(?:ure)?\.?\s*\d+[-\.]\d+\w?)", re.IGNORECASE),
    re.compile(r"圖\s*\d+[-\.]\d+\w?"),
]
_FIG_ID_NORMALIZE = re.compile(r"\bfig(?:ure)?\.?\s*", re.IGNORECASE)


def extract_figure_ids(text: str) -> list[str]:
    """Extract distinct figure IDs from chunk text (markers + inline mentions)."""
    found: set[str] = set()
    for pat in _FIG_REF_PATTERNS:
        for m in pat.finditer(text):
            raw = m.group(0)
            # strip "<!-- REF: " prefix if present
            raw = re.sub(r"<!--\s*REF:\s*", "", raw)
            # normalize "Figure 32-4" / "fig. 32.4" / "Fig 32-4" → "Fig 32-4"
            norm = _FIG_ID_NORMALIZE.sub("Fig ", raw).strip().rstrip(".,;:")
            # also normalize separator . → -
            norm = re.sub(r"(\d)\.(\d)", r"\1-\2", norm)
            found.add(norm)
    return sorted(found)


# =============================================================================
# Markdown parser — extract pages + heading hierarchy
# =============================================================================

PAGE_MARKER_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def parse_md_pages_and_headings(content: str) -> dict:
    """Parse markdown, return:
        {
          "lines": [(line_str, page_int_or_0), ...],
          "headings": [{"level": 1..3, "text": str, "line_idx": int, "page": int}, ...],
          "first_h1": str | None
        }
    Pages numbered from <!-- page N --> markers; lines before any marker get page=0.
    """
    lines = content.split("\n")
    out_lines: list[tuple[str, int]] = []
    headings: list[dict] = []
    current_page = 0
    first_h1: str | None = None

    for i, line in enumerate(lines):
        # Detect page marker: it occupies its own line typically
        m = PAGE_MARKER_RE.search(line)
        if m:
            current_page = int(m.group(1))
            # Don't emit the marker line itself as content
            out_lines.append(("", current_page))
            continue

        out_lines.append((line, current_page))

        h = HEADING_RE.match(line)
        if h and not (line.lstrip().startswith("```")):
            level = len(h.group(1))
            if level <= 3:
                heading_text = h.group(2).strip()
                if level == 1 and first_h1 is None:
                    first_h1 = heading_text
                headings.append({
                    "level": level,
                    "text": heading_text,
                    "line_idx": i,
                    "page": current_page,
                })

    return {"lines": out_lines, "headings": headings, "first_h1": first_h1}


# =============================================================================
# Parent / child builder — deterministic 3-tier rule
# =============================================================================

def _is_table_line(line: str) -> bool:
    return line.lstrip().startswith("|") and "|" in line.lstrip()[1:]


def _detect_table_block(lines_pages: list[tuple[str, int]], start: int) -> tuple[int, int] | None:
    """If lines_pages[start] starts a markdown table, return (start, end_exclusive). Else None.
    A 'table' is >= 2 consecutive lines starting with `|`."""
    n = len(lines_pages)
    if start >= n:
        return None
    if not _is_table_line(lines_pages[start][0]):
        return None
    end = start + 1
    while end < n and _is_table_line(lines_pages[end][0]):
        end += 1
    if end - start >= 2:
        return (start, end)
    return None


def _slice_text(lines_pages: list[tuple[str, int]], start: int, end_exclusive: int) -> tuple[str, int, int]:
    """Return (text, page_start, page_end) for a slice."""
    if end_exclusive <= start:
        return ("", 0, 0)
    seg = lines_pages[start:end_exclusive]
    page_seen = [p for _, p in seg if p > 0]
    page_start = page_seen[0] if page_seen else 0
    page_end = page_seen[-1] if page_seen else 0
    text = "\n".join(s for s, _ in seg).strip("\n")
    return (text, page_start, page_end)


def _split_paragraphs_to_target(
    text: str, page_start: int, page_end: int, target_tokens: int
) -> list[dict]:
    """Pack \\n\\n-separated paragraphs into sub-blocks of ~target_tokens each.
    Returns [{"text", "page_start", "page_end"}, ...]"""
    # We don't have page resolution per paragraph here, so we approximate by reusing
    # the slice's page span. This is acceptable for parents that span pages — page_start/end
    # comes from the parent slice anyway.
    paragraphs = re.split(r"\n\n+", text)
    out: list[dict] = []
    cur = ""
    cur_tok = 0
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        p_tok = tok_len(p)
        if cur and cur_tok + p_tok > target_tokens:
            out.append({"text": cur, "page_start": page_start, "page_end": page_end})
            cur = p
            cur_tok = p_tok
        else:
            cur = (cur + "\n\n" + p) if cur else p
            cur_tok += p_tok
    if cur.strip():
        out.append({"text": cur, "page_start": page_start, "page_end": page_end})
    return out


def build_parents(
    lines_pages: list[tuple[str, int]],
    headings: list[dict],
    book: str,
    file_rel: str,
    chapter: str,
    file_mtime: float,
) -> list[dict]:
    """Build parent records. Returns list of dicts with keys:
       text, section_path, section_path_raw, page_start, page_end, heading_origin, ordinal.
    parent_id assigned later (after we know heading_origin).
    """
    n_lines = len(lines_pages)

    # Determine subsection boundaries — H2 spans by default, fall back to file-level if no H2.
    h2_indices = [h for h in headings if h["level"] == 2]
    h3_indices = [h for h in headings if h["level"] == 3]

    sections: list[dict] = []  # {start, end, path_stack, heading_origin}

    if not h2_indices:
        # Rule (e): no H2s at all — fall back to page-block parents
        # Make a parent every ~1024 tokens of content.
        content_text, ps, pe = _slice_text(lines_pages, 0, n_lines)
        if content_text.strip():
            blocks = _split_paragraphs_to_target(content_text, ps, pe, 1024)
            for i, b in enumerate(blocks):
                sections.append({
                    "text": b["text"],
                    "page_start": b["page_start"],
                    "page_end": b["page_end"],
                    "h1_text": chapter or "",
                    "h2_text": "",
                    "h3_text": "",
                    "section_path_raw_parts": [],
                    "heading_origin": "page_fallback",
                })
        return _finalize_parents(sections, book, file_rel, chapter, file_mtime)

    # Build H2 segments
    raw_segments: list[dict] = []
    for i, h2 in enumerate(h2_indices):
        seg_start = h2["line_idx"]
        seg_end = h2_indices[i + 1]["line_idx"] if i + 1 < len(h2_indices) else n_lines
        text, ps, pe = _slice_text(lines_pages, seg_start, seg_end)
        if not text.strip():
            continue
        raw_segments.append({
            "h2": h2,
            "start": seg_start,
            "end": seg_end,
            "text": text,
            "page_start": ps,
            "page_end": pe,
        })

    # Pre-segment area (above first H2) — anything substantive belongs to a "preface-like" parent
    if h2_indices and h2_indices[0]["line_idx"] > 0:
        text, ps, pe = _slice_text(lines_pages, 0, h2_indices[0]["line_idx"])
        if tok_len(text) >= PARENT_MIN_TOKENS:
            sections.append({
                "text": text,
                "page_start": ps,
                "page_end": pe,
                "h1_text": chapter or "",
                "h2_text": "",
                "h3_text": "",
                "section_path_raw_parts": [],
                "heading_origin": "H2",  # treat as a degenerate H2-equivalent
            })

    # For each H2 segment, decide split rule
    for seg in raw_segments:
        seg_text = seg["text"]
        seg_tokens = tok_len(seg_text)
        seg_h2 = seg["h2"]

        # Check if this segment contains an oversized table that should keep parent atomic
        contained_h3s = [h for h in h3_indices if seg["start"] <= h["line_idx"] < seg["end"]]

        if seg_tokens <= PARENT_MAX_TOKENS:
            # Rule (a): default — H2 = 1 parent
            sections.append({
                "text": seg_text,
                "page_start": seg["page_start"],
                "page_end": seg["page_end"],
                "h1_text": chapter or "",
                "h2_text": seg_h2["text"],
                "h3_text": "",
                "section_path_raw_parts": [seg_h2["text"]],
                "heading_origin": "H2",
            })
            continue

        # Rule (b): check if oversize is solely a single big table
        # Walk the segment — if it contains a table block whose token-count is itself
        # > PARENT_MAX_TOKENS but ≤ TABLE_HARD_MAX_TOKENS, accept the oversized parent.
        # (Body-text oversize → fall to H3 split.)
        big_table = _find_oversized_atomic_table(lines_pages, seg["start"], seg["end"])
        if big_table is not None and tok_len(big_table) <= TABLE_HARD_MAX_TOKENS:
            sections.append({
                "text": seg_text,
                "page_start": seg["page_start"],
                "page_end": seg["page_end"],
                "h1_text": chapter or "",
                "h2_text": seg_h2["text"],
                "h3_text": "",
                "section_path_raw_parts": [seg_h2["text"]],
                "heading_origin": "H2",  # kept atomic, still H2-origin
            })
            continue

        # Rule (b'): split by H3
        if contained_h3s:
            # Pre-H3 area (between H2 line and first H3)
            pre_start = seg_h2["line_idx"] + 1  # skip the H2 line itself
            first_h3_line = contained_h3s[0]["line_idx"]
            if first_h3_line > pre_start:
                pre_text, pps, ppe = _slice_text(lines_pages, pre_start, first_h3_line)
                if tok_len(pre_text) >= PARENT_MIN_TOKENS:
                    sections.append({
                        "text": pre_text,
                        "page_start": pps,
                        "page_end": ppe,
                        "h1_text": chapter or "",
                        "h2_text": seg_h2["text"],
                        "h3_text": "",
                        "section_path_raw_parts": [seg_h2["text"]],
                        "heading_origin": "H3",  # came from an H2-with-H3-split context
                    })

            for j, h3 in enumerate(contained_h3s):
                h3_start = h3["line_idx"]
                h3_end = contained_h3s[j + 1]["line_idx"] if j + 1 < len(contained_h3s) else seg["end"]
                h3_text, hps, hpe = _slice_text(lines_pages, h3_start, h3_end)
                h3_tokens = tok_len(h3_text)

                if h3_tokens <= PARENT_MAX_TOKENS:
                    sections.append({
                        "text": h3_text,
                        "page_start": hps,
                        "page_end": hpe,
                        "h1_text": chapter or "",
                        "h2_text": seg_h2["text"],
                        "h3_text": h3["text"],
                        "section_path_raw_parts": [seg_h2["text"], h3["text"]],
                        "heading_origin": "H3",
                    })
                else:
                    # Rule (c): paragraph split
                    blocks = _split_paragraphs_to_target(h3_text, hps, hpe, 1024)
                    for k, b in enumerate(blocks):
                        sections.append({
                            "text": b["text"],
                            "page_start": b["page_start"],
                            "page_end": b["page_end"],
                            "h1_text": chapter or "",
                            "h2_text": seg_h2["text"],
                            "h3_text": h3["text"],
                            "section_path_raw_parts": [seg_h2["text"], h3["text"]],
                            "heading_origin": "paragraph_split",
                        })
        else:
            # No H3s → recursive paragraph split
            blocks = _split_paragraphs_to_target(seg_text, seg["page_start"], seg["page_end"], 1024)
            for k, b in enumerate(blocks):
                sections.append({
                    "text": b["text"],
                    "page_start": b["page_start"],
                    "page_end": b["page_end"],
                    "h1_text": chapter or "",
                    "h2_text": seg_h2["text"],
                    "h3_text": "",
                    "section_path_raw_parts": [seg_h2["text"]],
                    "heading_origin": "paragraph_split",
                })

    # Rule (d): merge adjacent micro-parents
    sections = _merge_small_adjacent_parents(sections)

    return _finalize_parents(sections, book, file_rel, chapter, file_mtime)


def _find_oversized_atomic_table(
    lines_pages: list[tuple[str, int]], start: int, end: int
) -> str | None:
    """Scan slice for a single table block that itself exceeds PARENT_MAX_TOKENS.
    Return its text if found, else None."""
    i = start
    while i < end:
        block = _detect_table_block(lines_pages, i)
        if block is None:
            i += 1
            continue
        bs, be = block
        if be > end:
            be = end
        text, _, _ = _slice_text(lines_pages, bs, be)
        if tok_len(text) > PARENT_MAX_TOKENS:
            return text
        i = be
    return None


def _merge_small_adjacent_parents(sections: list[dict]) -> list[dict]:
    """Merge pairs of adjacent parents both below PARENT_MIN_TOKENS into one."""
    if len(sections) < 2:
        return sections
    out: list[dict] = []
    i = 0
    while i < len(sections):
        cur = sections[i]
        # If current is small AND next is small AND they share an h2 ancestor, merge
        if (
            i + 1 < len(sections)
            and tok_len(cur["text"]) < PARENT_MIN_TOKENS
            and tok_len(sections[i + 1]["text"]) < PARENT_MIN_TOKENS
            and cur["h2_text"] == sections[i + 1]["h2_text"]
        ):
            nxt = sections[i + 1]
            merged = {
                **cur,
                "text": cur["text"] + "\n\n" + nxt["text"],
                "page_start": cur["page_start"] or nxt["page_start"],
                "page_end": nxt["page_end"] or cur["page_end"],
                "h3_text": "" if cur["h3_text"] != nxt["h3_text"] else cur["h3_text"],
                "section_path_raw_parts": cur["section_path_raw_parts"]
                if cur["h3_text"] == nxt["h3_text"]
                else cur["section_path_raw_parts"][:1],  # drop H3 if differing
                "heading_origin": "merged_small_parent",
            }
            out.append(merged)
            i += 2
        else:
            out.append(cur)
            i += 1
    return out


def _finalize_parents(
    sections: list[dict], book: str, file_rel: str, chapter: str, file_mtime: float
) -> list[dict]:
    """Compute parent_id, section_path strings, token_count, figure_ids, etc."""
    out = []
    for ordinal, sec in enumerate(sections):
        section_path_raw = " > ".join(sec.get("section_path_raw_parts") or [])
        section_path = normalize_section_path(section_path_raw)
        h_origin = sec["heading_origin"]
        text = sec["text"].strip()
        if not text or tok_len(text) < MIN_EMBED_TOKENS:
            continue
        pid_raw = "|".join([
            book, file_rel,
            sec["h1_text"], sec["h2_text"], sec["h3_text"],
            str(sec["page_start"]), str(ordinal),
            h_origin,
        ])
        parent_id = hashlib.md5(pid_raw.encode("utf-8", errors="replace")).hexdigest()
        fig_ids = extract_figure_ids(text)
        out.append({
            "parent_id": parent_id,
            "text": text,
            "file": file_rel,
            "book": book,
            "chapter": chapter,
            "section_path": section_path,
            "section_path_raw": section_path_raw,
            "page_start": int(sec["page_start"] or 0),
            "page_end": int(sec["page_end"] or 0),
            "token_count": tok_len(text),
            "heading_origin": h_origin,
            "figure_ids": fig_ids,
            "has_figure_ref": bool(fig_ids),
            "mtime": file_mtime,
        })
    return out


# =============================================================================
# Children — recursive splitter with atomicity precedence
# =============================================================================

# Sentence-end splitting (best-effort)
_ZH_SENT_END = re.compile(r"(?<=[。！？；])")
_EN_SENT_END_RE = re.compile(r"(?<=[\.!?])\s+(?=[A-Z一-鿿])")


def _split_at_sentences(text: str) -> list[str]:
    """Best-effort sentence split; abbrev list handled by post-filter."""
    # First split by Chinese punctuation
    parts: list[str] = []
    for chunk in _ZH_SENT_END.split(text):
        if chunk:
            # Then split by English sentence boundaries
            for sub in _EN_SENT_END_RE.split(chunk):
                if sub.strip():
                    parts.append(sub)
    # Heal abbreviations: if a part ends with an abbrev, merge with next
    merged: list[str] = []
    i = 0
    while i < len(parts):
        cur = parts[i].strip()
        last_word = cur.split()[-1] if cur.split() else ""
        if last_word in ENGLISH_ABBREVS and i + 1 < len(parts):
            cur = cur + " " + parts[i + 1].strip()
            i += 2
        else:
            i += 1
        merged.append(cur)
    return [p for p in merged if p.strip()]


def _build_children_from_text(
    text: str,
    parent_page_start: int,
    parent_page_end: int,
    target_tokens: int = CHILD_TARGET_TOKENS,
    overlap_tokens: int = CHILD_OVERLAP_TOKENS,
) -> list[dict]:
    """Recursive splitter (atomicity-first):
      1. TABLE block atomic (handled separately by table_fragment caller)
      2. \\n\\n paragraph
      3. \\n line
      4. sentence-end
      5. word
      6. char
    Returns list of {"text", "token_count", "page_start", "page_end"}."""
    if not text.strip():
        return []
    if tok_len(text) <= target_tokens:
        return [{
            "text": text,
            "token_count": tok_len(text),
            "page_start": parent_page_start,
            "page_end": parent_page_end,
        }]

    # Try paragraph split
    paragraphs = re.split(r"\n\n+", text)
    units: list[str]
    if len(paragraphs) > 1:
        units = paragraphs
    else:
        # Try line split
        lines = text.split("\n")
        if len(lines) > 1:
            units = lines
        else:
            # Try sentence split
            units = _split_at_sentences(text)
            if len(units) <= 1:
                # Fall back to word split
                words = text.split()
                if len(words) > 1:
                    units = words
                else:
                    # Last resort: char chunks
                    units = list(text)

    chunks: list[dict] = []
    cur = ""
    cur_tok = 0
    for u in units:
        u = u if isinstance(u, str) else str(u)
        u_tok = tok_len(u)
        if cur and cur_tok + u_tok > target_tokens:
            chunks.append({
                "text": cur,
                "token_count": cur_tok,
                "page_start": parent_page_start,
                "page_end": parent_page_end,
            })
            # overlap: prepend last `overlap_tokens` worth of cur to next
            if overlap_tokens > 0:
                cur_words = cur.split()
                # approximate overlap by taking trailing N tokens worth of words
                # we don't know exact word→token mapping cheaply; use 4×words as proxy
                prefix_words = cur_words[-max(1, overlap_tokens // 2):]
                cur = " ".join(prefix_words) + ("\n" if "\n" in u else " ") + u
                cur_tok = tok_len(cur)
            else:
                cur = u
                cur_tok = u_tok
        else:
            sep = "\n\n" if u in paragraphs else ("\n" if u in (text.split("\n")) else " ")
            cur = (cur + sep + u) if cur else u
            cur_tok += u_tok

    if cur.strip():
        chunks.append({
            "text": cur,
            "token_count": cur_tok,
            "page_start": parent_page_start,
            "page_end": parent_page_end,
        })

    return chunks


def _classify_chunk_kind(text: str) -> str:
    """Lenient detection: check first 3 lines."""
    lines = text.split("\n")[:3]
    table_lines = sum(1 for l in lines if l.lstrip().startswith("|"))
    if table_lines >= 2:
        # Could be table_fragment if part of a larger table; the indexer marks accordingly
        return "table"
    if any("<!-- REF:" in l for l in lines):
        return "figure_caption"
    return "body"


def _build_table_fragments(
    table_text: str, page_start: int, page_end: int
) -> list[dict]:
    """State machine: extract first 2 lines as header_lines (header + |---| separator),
    iterate body lines, accumulate by token count; on hitting CHILD_TARGET_TOKENS,
    emit fragment as `header + accumulated_body`. Returns list of {"text", "token_count",
    "page_start", "page_end", "is_fragment": bool}."""
    lines = table_text.split("\n")
    if len(lines) < 3:
        # tiny table — return as single non-fragment
        return [{
            "text": table_text,
            "token_count": tok_len(table_text),
            "page_start": page_start,
            "page_end": page_end,
            "is_fragment": False,
        }]
    header_lines = lines[:2]  # row + separator
    header_str = "\n".join(header_lines)
    header_tok = tok_len(header_str)
    body_lines = lines[2:]

    fragments: list[dict] = []
    cur_body: list[str] = []
    cur_tok = 0
    for bl in body_lines:
        bl_tok = tok_len(bl)
        if cur_body and cur_tok + bl_tok + header_tok > CHILD_TARGET_TOKENS:
            frag_text = header_str + "\n" + "\n".join(cur_body)
            fragments.append({
                "text": frag_text,
                "token_count": tok_len(frag_text),
                "page_start": page_start,
                "page_end": page_end,
                "is_fragment": True,
            })
            cur_body = [bl]
            cur_tok = bl_tok
        else:
            cur_body.append(bl)
            cur_tok += bl_tok

    if cur_body:
        frag_text = header_str + "\n" + "\n".join(cur_body)
        fragments.append({
            "text": frag_text,
            "token_count": tok_len(frag_text),
            "page_start": page_start,
            "page_end": page_end,
            "is_fragment": len(fragments) > 0,  # only mark as fragment if not the only one
        })

    return fragments


def build_children_for_parent(parent: dict) -> list[dict]:
    """Build child records for a single parent. Returns list of dicts ready for embedding
    (vector and metadata applied later)."""
    text = parent["text"]
    if tok_len(text) <= CHILD_TARGET_TOKENS:
        # Whole parent fits as a single child
        kind = _classify_chunk_kind(text)
        return [_make_child_dict(text, parent, idx=0, kind=kind, n_siblings=1)]

    # Detect oversized table block — split into table_fragments
    if _classify_chunk_kind(text) == "table" and tok_len(text) > CHILD_TARGET_TOKENS:
        frags = _build_table_fragments(text, parent["page_start"], parent["page_end"])
        out = []
        for i, frag in enumerate(frags):
            kind = "table_fragment" if frag.get("is_fragment") else "table"
            out.append(_make_child_dict(frag["text"], parent, idx=i, kind=kind, n_siblings=len(frags)))
        return out

    # Otherwise, recursive split
    chunks = _build_children_from_text(text, parent["page_start"], parent["page_end"])
    # Re-merge anything below CHILD_MIN_CHARS into previous chunk
    merged: list[dict] = []
    for c in chunks:
        if merged and len(c["text"]) < CHILD_MIN_CHARS:
            merged[-1]["text"] = merged[-1]["text"] + "\n\n" + c["text"]
            merged[-1]["token_count"] = tok_len(merged[-1]["text"])
        else:
            merged.append(c)

    out = []
    for i, c in enumerate(merged):
        kind = _classify_chunk_kind(c["text"])
        out.append(_make_child_dict(c["text"], parent, idx=i, kind=kind, n_siblings=len(merged), token_count_override=c["token_count"]))
    return out


def _make_child_dict(
    chunk_text: str,
    parent: dict,
    idx: int,
    kind: str,
    n_siblings: int,
    token_count_override: int | None = None,
) -> dict:
    """Construct a child record. heading_path prefix is added to embed/store text."""
    heading_prefix = f"[{parent['book']} — {parent['chapter']}"
    if parent["section_path"]:
        heading_prefix += f" > {parent['section_path']}"
    heading_prefix += "]\n"
    full_text = heading_prefix + chunk_text
    tcount = token_count_override or tok_len(full_text)
    fig_ids = extract_figure_ids(chunk_text)
    return {
        "text": full_text,
        "parent_id": parent["parent_id"],
        "file": parent["file"],
        "book": parent["book"],
        "chapter": parent["chapter"],
        "section_path": parent["section_path"],
        "section_path_raw": parent["section_path_raw"],
        "page_start": parent["page_start"],
        "page_end": parent["page_end"],
        "chunk_kind": kind,
        "chunk_idx": idx,
        "n_siblings": n_siblings,
        "token_count": tcount,
        "heading_origin": parent["heading_origin"],
        "figure_ids": fig_ids,
        "has_figure_ref": bool(fig_ids),
        "mtime": parent["mtime"],
    }


# =============================================================================
# Embedding (NaN handling + L2 normalize + latency watchdog)
# =============================================================================

def _l2_normalize(vec: list[float]) -> list[float]:
    s = math.sqrt(sum(v * v for v in vec))
    if s == 0 or math.isnan(s):
        return vec
    return [v / s for v in vec]


class LatencyWatchdog:
    def __init__(self, baseline_n: int, multiplier: int, trigger_consecutive: int):
        self.baseline_n = baseline_n
        self.multiplier = multiplier
        self.trigger = trigger_consecutive
        self.samples: list[float] = []
        self.consecutive_slow = 0
        self.baseline: float | None = None

    def observe(self, dt: float):
        if self.baseline is None:
            self.samples.append(dt)
            if len(self.samples) >= self.baseline_n:
                self.baseline = sum(self.samples) / len(self.samples)
                print(f"[watchdog] baseline established: {self.baseline:.2f}s/batch", flush=True)
            return
        if dt > self.baseline * self.multiplier:
            self.consecutive_slow += 1
            print(
                f"[watchdog] slow batch {self.consecutive_slow}/{self.trigger}: {dt:.1f}s "
                f"({dt / self.baseline:.0f}× baseline)",
                flush=True,
            )
            if self.consecutive_slow >= self.trigger:
                raise WatchdogAbort(
                    f"[FATAL] Batch latency degraded {self.multiplier}× for "
                    f"{self.trigger} consecutive batches — Ollama may have OOMed and "
                    f"silently fell back to CPU. Restart Ollama, verify nvidia-smi shows GPU usage, "
                    f"and re-run with --incremental to resume."
                )
        else:
            self.consecutive_slow = 0


def upsert_error_log(log: dict, meta: dict, error_type: str, error_msg: str):
    """meta should have file, parent_id, chunk_idx, text (or text_preview)."""
    eid = f"{meta.get('file','?')}:{meta.get('parent_id','?')}:{meta.get('chunk_idx','?')}"
    now = now_iso()
    if eid in log:
        log[eid]["last_seen"] = now
        log[eid]["retry_count"] = log[eid].get("retry_count", 0) + 1
        if log[eid]["retry_count"] >= 3:
            log[eid]["status"] = "permanent"
        log[eid]["error_type"] = error_type
        log[eid]["error_msg"] = error_msg
    else:
        text_preview = (meta.get("text") or meta.get("text_preview") or "")[:200]
        log[eid] = {
            "id": eid,
            "status": "pending",
            "first_seen": now,
            "last_seen": now,
            "retry_count": 0,
            "file": meta.get("file"),
            "parent_id": meta.get("parent_id"),
            "chunk_idx": meta.get("chunk_idx"),
            "text_preview": text_preview,
            "error_type": error_type,
            "error_msg": error_msg,
        }


def compact_and_cleanup(table, label: str = "", older_than: timedelta = PRUNE_WINDOW_FINAL) -> None:
    """Compact fragments AND purge old on-disk versions.

    compact_files() alone makes disk usage WORSE: it writes the merged
    fragments as yet another version while every previous version stays on
    disk. LanceDB never removes old versions on its own (observed: 51
    versions, 13 GB on disk for an 8 GB table), so cleanup must follow.

    `older_than` keeps a retention window rather than purging back to the
    current version: a search re-opens the table per query, so a reader that
    started moments ago is still holding a version this run has superseded.
    """
    try:
        table.optimize(cleanup_older_than=older_than, delete_unverified=True)
        try:
            print(f"[optimize] {label or 'table'}: pruned (older_than={older_than}); "
                  f"{len(table.list_versions())} version(s) remain", flush=True)
        except Exception:
            pass
    except Exception:
        # Older lancedb without Table.optimize()
        try:
            table.compact_files()
            table.cleanup_old_versions(older_than=older_than)
        except Exception as e:
            print(f"[cleanup] version cleanup skipped: {e}", flush=True)
