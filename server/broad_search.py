"""
broad_search — collect everything relevant to one question in a single tool call.

A model asked to "list all passages about X" used to loop: textbook_search, then
lecture_search, then vault_search, each with one query, each re-worded a few times
(measured: about 12 calls per question). This module is the logic of the one tool
that replaces the loop:

    1. phrasings: the question, plus the caller's `queries`, or (when none are given
       and VAULT_SEARCH_REWRITE_CMD is set) a rewrite command's output;
    2. every phrasing is searched in every corpus (textbook, lecture, vault); the three
       corpora are searched at the same time, each one phrasing after the other;
    3. per corpus the rankings are fused by reciprocal rank (a passage that several
       phrasings find ranks above one that a single phrasing found first);
    4. the merged pool is re-scored against the ORIGINAL question by the local
       cross-encoder when it is available;
    5. passages of the same unit (one chapter file of a book or lecture, one top-level
       section of a vault note) collapse into one entry, and the top `n_results` units
       come back as one list, each with an excerpt that starts where the search matched.

The module is pure logic: the searches and the scorer are injected (mcp_server.py wires
the real ones), so it is tested without an index, a GPU or a network.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

RRF_K = 60
DEFAULT_N = 40           # list length: Opus + the single-corpus tools listed 37 units on average
MAX_N = 100
PER_QUERY_N = 30         # results asked of each corpus per phrasing (vault_search caps at 30)
VAULT_SECTIONS = 5       # sections kept per vault note and phrasing (vault_search returns one by default)
MAX_QUERIES = 12         # caller phrasings kept, besides the question itself
MAX_QUERY_CHARS = 500
EXCERPT_CHARS = 300
MAX_POOL = 200           # the reranker service scores at most this many documents per request
POOL_PER_CORPUS = 150    # candidates per corpus that reach the reranker (scored MAX_POOL at a time)
RERANK_DOC_CHARS = 2000  # the cross-encoder truncates at its own token limit anyway
CORPORA = ("textbook", "lecture", "vault")


class CorpusUnavailable(Exception):
    """A corpus that cannot be searched here (index not built, no vault configured)."""


# --------------------------------------------------------------------------- phrasings

def clean_queries(question: str, queries) -> list[str]:
    """[question, *distinct caller phrasings]: stripped, empty and duplicate ones
    dropped, over-long ones cut, at most MAX_QUERIES phrasings besides the question."""
    out = [question.strip()]
    seen = {out[0].casefold()}
    extra = 0
    if isinstance(queries, str):
        queries = [queries]
    for q in queries or []:
        if not isinstance(q, str):
            continue
        q = " ".join(q.split())[:MAX_QUERY_CHARS]
        if not q or q.casefold() in seen:
            continue
        seen.add(q.casefold())
        out.append(q)
        extra += 1
        if extra >= MAX_QUERIES:
            break
    return out


def parse_rewrites(text: str, n: int) -> list[str]:
    """One phrasing per line; list bullets / numbering and blank lines are dropped."""
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip() for ln in text.splitlines()]
    return [ln for ln in lines if ln][:n]


def split_command(cmd: str) -> list[str]:
    """A command line as argv. Quotes group words on every platform; on Windows a
    backslash stays a backslash, so `"C:\\Python312\\python.exe" script.py` works."""
    if os.name != "nt":
        return shlex.split(cmd)
    return [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t
            for t in shlex.split(cmd, posix=False)]


def split_rewrite_output(text: str, n: int) -> tuple[list[str], list[str]]:
    """(phrasings, terms) from a rewrite command's output. A line `terms: a | b | c` carries
    literal terms for the lexical sweep; every other line is one phrasing."""
    phrasing_lines, terms = [], []
    for ln in text.splitlines():
        m = re.match(r"^\s*terms?\s*[:：]\s*(.*)$", ln, re.IGNORECASE)
        if m:
            terms += [t for t in re.split(r"[|;]", m.group(1))]
        else:
            phrasing_lines.append(ln)
    return parse_rewrites(chr(10).join(phrasing_lines), n), terms


def rewrite_queries(question: str, n: int, cmd: str, timeout: float = 60.0) -> tuple[list[str], str | None]:
    """Phrasings from the configured rewrite command: it gets the question on stdin
    (and VAULT_SEARCH_REWRITE_N in its environment) and prints one phrasing per line.
    Returns (phrasings, note); a failure yields ([], reason) — the search then runs on
    the question alone, never fails because of the rewriter."""
    out, _terms, note = rewrite_with_terms(question, n, cmd, timeout)
    return out, note


def rewrite_with_terms(question: str, n: int, cmd: str,
                       timeout: float = 60.0) -> tuple[list[str], list[str], str | None]:
    """rewrite_queries plus the literal terms the command printed on `terms:` lines:
    (phrasings, terms, note)."""
    if not cmd.strip():
        return [], [], "no rewrite command configured (VAULT_SEARCH_REWRITE_CMD)"
    try:
        argv = split_command(cmd)
        env = dict(os.environ, VAULT_SEARCH_REWRITE_N=str(n), PYTHONIOENCODING="utf-8")
        p = subprocess.run(argv, input=question.encode("utf-8"), capture_output=True,
                           timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return [], [], f"rewrite command timed out after {timeout:.0f}s"
    except (OSError, ValueError) as e:
        return [], [], f"rewrite command failed to start: {type(e).__name__}: {str(e)[:120]}"
    if p.returncode != 0:
        tail = p.stderr.decode("utf-8", errors="replace").strip()[-160:]
        return [], [], f"rewrite command exited {p.returncode}: {tail}"
    out, terms = split_rewrite_output(p.stdout.decode("utf-8", errors="replace"), n)
    return (out, terms, None) if out else ([], terms, "rewrite command printed no phrasings")


# --------------------------------------------------------------------------- candidates

def _cap(text: str, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rstrip() + "…"


def excerpt(text: str, n: int) -> str:
    """The first `n` characters of a passage with its line structure kept (list items and
    table rows stay readable); blank lines and trailing spaces are dropped, a cut ends in `…`.
    A shorter cut of the same passage is a prefix of a longer one."""
    lines = [ln.rstrip() for ln in str(text or "").splitlines()]
    flat = chr(10).join(ln for ln in lines if ln.strip())
    return flat if len(flat) <= n else flat[:n].rstrip() + "…"


def hit_start(text: str, hit: str) -> int | None:
    """Offset in `text` of the passage `hit` (the child chunk the search matched), or None."""
    probe = (hit or "").strip()[:60]
    if len(probe) < 12:
        return None
    i = text.find(probe)
    if i >= 0:
        return i
    words = probe.split()[:8]
    if len(words) < 3:
        return None
    m = re.search(r"\s+".join(re.escape(w) for w in words), text)
    return m.start() if m else None


def hit_excerpt(text: str, hit: str, n: int) -> str:
    """Like excerpt(), but it starts one line above the matched passage (at the head of the
    text when the passage is not found or sits in the first lines): the excerpt shows what
    matched, not whatever opens the section. The start does not depend on `n`, so a shorter
    cut of a passage is still a prefix of a longer one."""
    text = str(text or "")
    i = hit_start(text, hit)
    if not i:
        return excerpt(text, n)
    nl = text.rfind("\n", 0, i)                        # the line break above the matched line
    prev = text.rfind("\n", 0, nl) if nl > 0 else -1   # ... and the one above that
    start = prev + 1 if prev >= 0 else 0
    if start <= 0:
        return excerpt(text, n)
    body = excerpt(text[start:], n)
    return "…" + chr(10) + body if body else body


def normalize_passage(r: dict, corpus: str) -> dict:
    """A textbook_search / lecture_search raw result as a candidate. Its unit is the file
    (a chapter); `hit` is the child chunk the search matched inside `text` (the parent)."""
    text = r.get("parent_text") or r.get("text") or ""
    return {"corpus": corpus, "key": (corpus, r.get("parent_id") or (r.get("file"), r.get("section_path"))),
            "unit": (corpus, r.get("file", "")),
            "file": r.get("file", ""), "title": r.get("book", ""),
            "section": r.get("section") or r.get("section_path") or "",
            "pages": _pages(r), "text": text, "hit": r.get("text") or "", "raw": r}


def vault_unit(file: str, section: str) -> tuple:
    """A vault note's unit: the file and the top-level heading of the section."""
    top = unicodedata.normalize("NFKC", (section or "").split(" > ")[0])
    return ("vault", file, " ".join(top.split()))


def normalize_vault(r: dict, part: dict | None = None) -> dict:
    """A vault_search raw result (include_excerpt=True) as a candidate. `part` is one of
    its `parts` (vault_search with split_sections): a section, its text, the child that matched."""
    section = part["section"] if part else r.get("section", "")
    text = (part["excerpt"] if part else r.get("excerpt")) or ""
    hit = (part.get("hit") if part else r.get("hit")) or ""
    return {"corpus": "vault", "key": ("vault", r.get("file", ""), section),
            "unit": vault_unit(r.get("file", ""), section),
            "file": r.get("file", ""), "title": r.get("note", ""), "section": section,
            "folder": r.get("folder", ""), "pages": "", "text": text, "hit": hit, "raw": r}


def vault_candidates(r: dict) -> list[dict]:
    """One candidate per section vault_search kept for the note (just one without `parts`)."""
    parts = r.get("parts") or []
    return [normalize_vault(r, p) for p in parts] or [normalize_vault(r)]


def _pages(r: dict) -> str:
    pps, ppe = r.get("printed_page_start"), r.get("printed_page_end")
    ps, pe = r.get("page_start", 0), r.get("page_end", 0)
    if pps:
        return f"p.{pps}-{ppe}" if ppe and ppe != pps else f"p.{pps}"
    if ps:
        return f"PDF p.{ps}-{pe}" if pe and pe != ps else f"PDF p.{ps}"
    return ""


def fuse(runs: list[list[dict]], k: int = RRF_K) -> list[dict]:
    """Reciprocal-rank fusion of one corpus's per-phrasing rankings (`runs[i]` is the
    candidate list phrasing i returned, best first). A candidate keeps the first copy
    seen, plus `rrf` (sum of 1/(k+rank)), `hits` ({phrasing index: rank}) and `n_hits`.
    Ordered by rrf, then by first appearance."""
    by_key: dict = {}
    order: list = []
    for qi, run in enumerate(runs):
        seen = set()
        for rank, c in enumerate(run, 1):
            key = c["key"]
            if key in seen:
                continue
            seen.add(key)
            if key not in by_key:
                by_key[key] = dict(c, rrf=0.0, hits={})
                order.append(key)
            by_key[key]["rrf"] += 1.0 / (k + rank)
            by_key[key]["hits"][qi] = rank
    out = [by_key[key] for key in order]
    for c in out:
        c["n_hits"] = len(c["hits"])
        c["rrf"] = round(c["rrf"], 6)
    out.sort(key=lambda c: -c["rrf"])      # stable: ties keep first appearance
    return out


def unit_of(c: dict):
    return c.get("unit") or c["key"]


def merge_units(ordered: list[dict]) -> list[dict]:
    """The first (best) candidate of every unit, in order. It keeps its own excerpt and gains
    `also` (the unit's other passages: section + pages), `n_parts`, and an `n_hits` over all
    of the unit's candidates (distinct phrasings that found any of them)."""
    by_unit: dict = {}
    out: list[dict] = []
    for c in ordered:
        u = unit_of(c)
        first = by_unit.get(u)
        if first is None:
            first = by_unit[u] = dict(c, also=[], n_parts=1, _hits=set(c["hits"]))
            out.append(first)
            continue
        first["n_parts"] += 1
        first["_hits"] |= set(c["hits"])
        if c.get("n_terms", 0) > first.get("n_terms", 0):
            first["n_terms"], first["matched"] = c["n_terms"], c["matched"]
        label = " ".join(x for x in (c.get("section"), c.get("pages")) if x)
        if label and label not in first["also"]:
            first["also"].append(label)
    for c in out:
        c["n_hits"] = len(c.pop("_hits"))
    return out


def rerank_doc(c: dict) -> str:
    head = " · ".join(x for x in (c.get("title"), c.get("section")) if x)
    body = _cap(c.get("text", ""), RERANK_DOC_CHARS)
    return head + "\n" + body if head and body else head or body


# --------------------------------------------------------------------------- the search

def _search_corpus(fn: Callable[[str], list[dict]], queries: list[str], corpus: str):
    """Every phrasing in one corpus, one after the other: (fused, failures, notes). `fused`
    is None when the corpus cannot be searched (the reason is in the notes)."""
    runs, failures, notes = [], 0, []
    for q in queries:
        try:
            runs.append(fn(q))
        except CorpusUnavailable as e:
            return None, 0, [f"{corpus}: not searched ({e})"]
        except Exception as e:  # noqa: BLE001 — one bad corpus must not sink the call
            failures += 1
            if failures == 1:
                notes.append(f"{corpus}: a search failed ({type(e).__name__}: {str(e)[:120]})")
            runs.append([])
    return fuse(runs), failures, notes


def collect(question: str, queries: list[str], searchers: dict[str, Callable[[str], list[dict]]], *,
            n_results: int = DEFAULT_N, scorer: Callable[[str, list[str]], list[float]] | None = None,
            prior: Callable[[dict], float] | None = None, merge: bool = True,
            parallel: bool = True, pool_per_corpus: int | None = None,
            extras: Callable[[], tuple[list[dict], list[str]]] | None = None) -> dict:
    """Run every phrasing in every corpus, fuse, rerank, merge by unit, cut.

    `searchers[corpus](phrasing)` returns that corpus's candidates (normalize_* dicts),
    best first, and raises CorpusUnavailable when the corpus cannot be searched. The corpora
    are searched on one thread each when `parallel`. `scorer(question, docs)` returns one
    cross-encoder score per doc, or raises; it gets at most MAX_POOL docs per call.
    `merge=False` keeps every passage as its own entry (the older behaviour). `extras()` returns
    (candidates, notes) found some other way (the lexical sweep); it runs beside the searches, and
    its candidates are scored with the pool but are not cut to the per-corpus pool size.
    Returns {"results", "rrf_order", "notes", "per_corpus", "reranked", "n_candidates", "n_units"}.
    """
    n_results = max(1, min(int(n_results), MAX_N))
    # a merged list needs more candidates than entries: one unit often holds several passages
    pool_n = min(max(30, 3 * n_results), pool_per_corpus or POOL_PER_CORPUS)
    notes: list[str] = []
    pool: list[dict] = []
    per_corpus: dict[str, dict] = {}
    active = [(c, searchers[c]) for c in CORPORA if searchers.get(c) is not None]

    def run_extras():
        try:
            return extras()
        except Exception as e:  # noqa: BLE001 — the sweep is an addition, never a reason to fail
            return [], [f"lexical sweep failed ({type(e).__name__}: {str(e)[:120]})"]

    extra_cands: list[dict] = []
    t_search = time.time()
    if parallel and len(active) + bool(extras) > 1:
        with ThreadPoolExecutor(max_workers=len(active) + 1) as ex:
            fut = ex.submit(run_extras) if extras else None
            done = list(ex.map(lambda cf: _search_corpus(cf[1], queries, cf[0]), active))
            if fut:
                extra_cands, xnotes = fut.result()
                notes += xnotes
    else:
        done = [_search_corpus(fn, queries, corpus) for corpus, fn in active]
        if extras:
            extra_cands, xnotes = run_extras()
            notes += xnotes
    search_ms = int((time.time() - t_search) * 1000)
    for (corpus, _fn), (fused, failures, cnotes) in zip(active, done):
        notes += cnotes
        if fused is None:
            continue
        per_corpus[corpus] = {"candidates": len(fused), "failures": failures}
        pool += fused[:pool_n]
    if extra_cands:
        pool += extra_cands

    reranked = False
    t_rerank = time.time()
    if scorer is not None and len(pool) > 1:
        try:
            docs = [rerank_doc(c) for c in pool]
            scores: list[float] = []
            for i in range(0, len(docs), MAX_POOL):
                batch = docs[i:i + MAX_POOL]
                part = scorer(question, batch)
                if len(part) != len(batch):
                    raise ValueError(f"{len(part)} scores for {len(batch)} docs")
                scores += list(part)
            for c, s in zip(pool, scores):
                c["rerank"] = round(float(s), 4)
                c["final"] = float(s) + (prior(c) if prior else 0.0)
            reranked = True
        except Exception as e:  # noqa: BLE001 — soft, like every other reranker use
            notes.append(f"not reranked ({type(e).__name__}: {str(e)[:120]})")
    rerank_ms = int((time.time() - t_rerank) * 1000) if reranked else 0
    rrf_order = sorted(pool, key=lambda c: -c["rrf"])
    ordered = sorted(pool, key=lambda c: (-c["final"], -c["rrf"])) if reranked else rrf_order
    units = merge_units(ordered) if merge else ordered
    return {"results": units[:n_results], "rrf_order": rrf_order, "notes": notes,
            "per_corpus": per_corpus, "reranked": reranked, "n_candidates": len(pool),
            "n_units": len(units), "n_lexical": len(extra_cands),
            "rerank_ms": rerank_ms, "search_ms": search_ms}


# --------------------------------------------------------------------------- grading

GRADE_PASSAGE_CHARS = 800   # text per passage sent to the grade command
LOW_GRADE_EXCERPT = 120     # excerpt of a passage graded just at the keep line
LOW_GRADE_ALSO = 2          # `also in this file` entries shown for it


def skipped(c: dict, skip: list[str]) -> bool:
    """A vault passage in a folder that must never leave the machine (VAULT_SEARCH_GRADE_SKIP)."""
    if c.get("corpus") != "vault" or not skip:
        return False
    paths = [str(c.get("file") or "").replace("\\", "/"), str(c.get("folder") or "").replace("\\", "/")]
    return any(x == pre or x.startswith(pre + "/") for x in paths for pre in skip if x)


def grade_text(c: dict, chars: int = GRADE_PASSAGE_CHARS) -> str:
    """What the grade command sees of one list entry: where it is, its other matching sections,
    and the text from the match on."""
    head = " · ".join(x for x in (c.get("title"), c.get("section"), c.get("pages")) if x)
    lines = [f"[{c.get('corpus')}] {head}"]
    if c.get("also"):
        lines.append("also in this file: " + "; ".join(c["also"][:6]))
    body = " ".join(hit_excerpt(c.get("text", ""), c.get("hit", ""), chars).split())
    if body:
        lines.append(body)
    return chr(10).join(lines)


def grade(question: str, units: list[dict], cmd: str, timeout: float = 90.0,
          skip: list[str] | None = None) -> tuple[list, str | None]:
    """A 0-3 grade per unit from the configured grade command, or None for a unit that was not
    graded (in a skip folder, or the command gave it no grade). The command gets
    {"question", "passages": [{"id", "text"}]} as JSON on stdin and prints
    [{"id", "g"}, ...]; skip-folder units are never in its input. Returns (grades, note); any
    failure grades nothing and says why in the note — the list is then returned unfiltered."""
    grades: list = [None] * len(units)
    send = [i for i, c in enumerate(units) if not skipped(c, skip or [])]
    if not send:
        return grades, None
    payload = {"question": question,
               "passages": [{"id": str(i + 1), "text": grade_text(units[i])} for i in send]}
    try:
        p = subprocess.run(split_command(cmd), input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                           capture_output=True, timeout=timeout, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    except subprocess.TimeoutExpired:
        return grades, f"not graded: grade command timed out after {timeout:.0f}s"
    except (OSError, ValueError) as e:
        return grades, f"not graded: grade command failed to start: {type(e).__name__}: {str(e)[:120]}"
    if p.returncode != 0:
        tail = p.stderr.decode("utf-8", errors="replace").strip()[-160:]
        return grades, f"not graded: grade command exited {p.returncode}: {tail}"
    try:
        got = {str(x["id"]): int(x["g"]) for x in json.loads(p.stdout.decode("utf-8", errors="replace"))
               if isinstance(x, dict) and x.get("g") is not None}
    except (ValueError, TypeError, KeyError):
        return grades, "not graded: grade command printed no JSON grade list"
    sent = {str(i + 1) for i in send}
    for k, g in got.items():
        if k in sent and 0 <= g <= 3:
            grades[int(k) - 1] = g
    if not any(g is not None for g in grades):
        return grades, "not graded: the grade command graded no passage"
    return grades, None


def keep_graded(units: list[dict], grades: list, keep: int) -> tuple[list[dict], int]:
    """Units graded `keep` or above, and ungraded ones, in list order, each with its `grade`
    (None = not graded). Also returns how many were dropped."""
    out = []
    for c, g in zip(units, grades):
        if g is None or g >= keep:
            out.append(dict(c, grade=g))
    return out, len(units) - len(out)


# --------------------------------------------------------------------------- rendering

def render(question: str, queries: list[str], out: dict, *, roots: dict[str, str] | None = None,
           excerpt_chars: int = EXCERPT_CHARS, describe: Callable[[dict], str] | None = None,
           at_hit: bool = True) -> str:
    """The list as compact Markdown: one block per passage with its corpus, location, how
    many phrasings found it, and a short excerpt that starts where the search matched
    (`at_hit`; the head of the passage otherwise). `roots` says what each corpus's `file`
    paths are relative to."""
    results = out["results"]
    if not results:
        msg = f'No passages found for "{question}".'
        return msg + ("\n" + "\n".join(f"- {n}" for n in out["notes"]) if out["notes"] else "")
    counts = {c: sum(1 for r in results if r["corpus"] == c) for c in CORPORA}
    by = ", ".join(f"{n} {c}" for c, n in counts.items() if n)
    lines = [f'# broad_search: "{question}" — {len(results)} passages ({by})', "",
             f"{len(queries)} phrasings × {len(out['per_corpus'])} corpora, "
             f"{out['n_candidates']} candidates pooled into {out.get('n_units', out['n_candidates'])} units, "
             + ("ordered by the cross-encoder against the question" if out["reranked"]
                else "ordered by rank fusion (not reranked)")
             + ". 'hit' = how many phrasings found the passage."]
    for c, root in (roots or {}).items():
        if root and counts.get(c):
            lines.append(f"{c} files are relative to `{root}`")
    lines.append("")
    for i, r in enumerate(results, 1):
        if r["corpus"] == "vault":
            head = f"{i}. [vault] [[{r['title']}]]"
            if r.get("section"):
                head += f" · {r['section']}"
            if r.get("folder"):
                head += f" · {r['folder']}"
        else:
            head = f"{i}. [{r['corpus']}] **{r['title']}**"
            if r.get("section"):
                head += f" · {r['section']}"
            if r.get("pages"):
                head += f" · {r['pages']}"
        head += f" · hit {r['n_hits']}/{len(queries)}"
        if r.get("n_terms"):
            head += f" · {r['n_terms']} terms"
        low = False
        if "grade" in r:
            head += " · not graded" if r["grade"] is None else f" · grade {r['grade']}"
            low = r["grade"] is not None and r["grade"] < 3
        lines.append(head)
        lines.append(f"   ({r['file']})")
        prov = describe(r) if describe else ""
        if prov:
            lines.append(f"   source: {prov}")
        if r.get("matched") and r.get("grade") is None:   # a grade says more than the term count
            lines.append("   matched: " + ", ".join(r["matched"][:6])
                         + (f", +{len(r['matched']) - 6} more" if len(r["matched"]) > 6 else ""))
        also = r.get("also") or []
        n_also = LOW_GRADE_ALSO if low else 4
        if also:
            lines.append("   also in this file: " + "; ".join(also[:n_also])
                         + (f"; +{len(also) - n_also} more" if len(also) > n_also else ""))
        ex = ""
        cut = min(excerpt_chars, LOW_GRADE_EXCERPT) if low else excerpt_chars
        if cut > 0:
            ex = (hit_excerpt(r.get("text", ""), r.get("hit", ""), cut) if at_hit
                  else excerpt(r.get("text", ""), cut))
        if ex:
            lines.append("   " + ex.replace(chr(10), chr(10) + "   "))
        lines.append("")
    for n in out["notes"]:
        lines.append(f"> note: {n}")
    return "\n".join(lines).rstrip()
