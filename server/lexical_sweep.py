"""
Lexical sweep for broad_search: find every file that literally contains the question's terms.

A semantic search ranks passages by meaning, so "every chapter that mentions claw hand, griffe
or Volkmann's" is a long tail it only partly reaches. A model that greps a library does reach it
(it lists the words a relevant passage must contain and scans all files). This module is that
scan: the caller (or the rewrite command) supplies the terms, ripgrep scans the corpus folders,
the best `MAX_UNITS` files by number of distinct terms are cut into windows around their hits,
and each window becomes a candidate the cross-encoder scores against the question together with
the semantic candidates.

Pure logic plus one subprocess (ripgrep). Which files may be shown (indexed, in scope, not a
superseded edition) is decided by an injected `accept(file)` — mcp_server.py wires the real one.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import Callable

MAX_TERMS = 25
MAX_TERM_CHARS = 60
MAX_UNITS = 300           # files kept after the scan, best first (most distinct terms)
PER_FILE_MATCHES = 50     # ripgrep --max-count: matching lines read per file
HIT_LINES = 3             # first matching lines of a file that get a window
MAX_WINDOWS = 2           # windows per file
WINDOW_BEFORE = 5
WINDOW_AFTER = 12
SCAN_TIMEOUT = float(os.environ.get("VAULT_SEARCH_LEXICAL_TIMEOUT", "30"))   # seconds per ripgrep run (two per corpus folder at most)


# --------------------------------------------------------------------------- terms

def clean_terms(terms) -> list[str]:
    """The distinct, usable terms: bullets and numbering stripped, empty, over-long and
    duplicate ones dropped, at most MAX_TERMS."""
    if isinstance(terms, str):
        terms = [terms]
    out, seen = [], set()
    for t in terms or []:
        if not isinstance(t, str):
            continue
        t = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", t).strip()
        t = " ".join(t.split())
        if not t or len(t) > MAX_TERM_CHARS or t.casefold() in seen:
            continue
        seen.add(t.casefold())
        out.append(t)
        if len(out) >= MAX_TERMS:
            break
    return out


def is_abbreviation(t: str) -> bool:
    """A term of 1-4 letters or digits ("OA", "AS", "ECG"): matched as a whole word only, so
    "OA" does not find "coat"."""
    return bool(re.fullmatch(r"[A-Za-z0-9]{1,4}", t))


def term_variants(t: str) -> list[str]:
    """The strings searched for one term (case-insensitively): the term, and for a Latin-script
    term of several words also the hyphenated spelling ("claw hand" finds "claw-hand")."""
    out = [t]
    if re.search(r"[A-Za-z]", t) and " " in t:
        out.append(t.replace(" ", "-"))
    return out


def parse_terms_line(text: str) -> list[str]:
    """Terms from one `terms: a | b | c` line of a rewrite command's output."""
    return clean_terms([p for p in re.split(r"[|;\n]", text)])


# --------------------------------------------------------------------------- the scan

def find_rg() -> list[str] | None:
    """ripgrep's argv: VAULT_SEARCH_RG (a command line), else `rg` on PATH, else None."""
    cmd = os.environ.get("VAULT_SEARCH_RG", "").strip()
    if cmd:
        from broad_search import split_command
        return split_command(cmd)
    found = shutil.which("rg")
    return [found] if found else None


def _run_rg(rg: list[str], root, patterns: list[str], fixed: bool, timeout: float) -> tuple[bytes, bool]:
    """(stdout, complete) of one ripgrep run: `file NUL line:matched text` per match."""
    argv = [*rg, "-i", "-n", "-o", "--no-heading", "--null", "--max-count", str(PER_FILE_MATCHES),
            "--glob", "*.md"] + (["-F"] if fixed else [])
    for p in patterns:
        argv += ["-e", p]
    argv.append(".")
    try:
        p = subprocess.run(argv, cwd=str(root), capture_output=True, timeout=timeout,
                           env=dict(os.environ, ARGV0="rg"))
    except subprocess.TimeoutExpired as e:
        return e.stdout or b"", False
    if p.returncode not in (0, 1):
        raise RuntimeError(f"ripgrep exited {p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[-160:]}")
    return p.stdout, True


def scan(root: str | Path, terms: list[str], rg: list[str],
         timeout: float = SCAN_TIMEOUT) -> tuple[dict[str, dict], bool]:
    """ripgrep over the .md files under `root`: ({relative file: {"terms": {term index},
    "n": matching lines, "lines": [first HIT_LINES line numbers]}}, complete). Raises on a
    ripgrep error (exit 2). A scan that outlasts `timeout` (a folder not read since the disk
    cache was dropped can take a minute) is cut: the matches found so far are returned with
    complete=False, and the next scan is faster because the files are cached by then.

    Terms are searched as fixed strings (ripgrep: 0.7 s for 23 terms over 600 MB; the same terms
    as escaped regexes: 45 s); the abbreviations, which need word boundaries, are a second,
    regex run."""
    owner: dict[str, int] = {}                  # lower-cased searched string -> term index
    fixed, abbrev = [], []
    for i, t in enumerate(terms):
        for v in term_variants(t):
            owner.setdefault(v.lower(), i)
            (abbrev if is_abbreviation(v) else fixed).append(v)
    runs = []
    if fixed:
        runs.append(_run_rg(rg, root, fixed, True, timeout))
    if abbrev:
        runs.append(_run_rg(rg, root, [r"\b" + re.escape(a) + r"\b" for a in abbrev], False, timeout))
    out: dict[str, dict] = {}
    for stdout, _ok in runs:
        for ln in stdout.decode("utf-8", errors="replace").splitlines():
            path, sep, rest = ln.partition("\0")
            if not sep:
                continue
            num, _, match = rest.partition(":")
            idx = owner.get(match.lower())
            if idx is None or not num.isdigit():
                continue
            rel = path.replace("\\", "/")
            rel = rel[2:] if rel.startswith("./") else rel
            d = out.setdefault(rel, {"terms": set(), "n": 0, "lines": []})
            d["terms"].add(idx)
            d["n"] += 1
            if int(num) not in d["lines"] and len(d["lines"]) < HIT_LINES:
                d["lines"].append(int(num))
    return out, all(ok for _o, ok in runs)


def best_units(hits: dict[str, dict], limit: int = MAX_UNITS) -> list[str]:
    """Files ordered by distinct terms matched, then by matches; the first `limit`."""
    return sorted(hits, key=lambda f: (-len(hits[f]["terms"]), -hits[f]["n"], f))[:limit]


def cut(hits_by_corpus: dict[str, dict[str, dict]], limit: int = MAX_UNITS) -> dict[str, dict[str, dict]]:
    """The best `limit` files over all corpora (distinct terms, then matches), still grouped
    by corpus."""
    ranked = sorted(((c, f) for c, h in hits_by_corpus.items() for f in h),
                    key=lambda cf: (-len(hits_by_corpus[cf[0]][cf[1]]["terms"]),
                                    -hits_by_corpus[cf[0]][cf[1]]["n"], cf))[:limit]
    out: dict[str, dict[str, dict]] = {c: {} for c in hits_by_corpus}
    for c, f in ranked:
        out[c][f] = hits_by_corpus[c][f]
    return out


# --------------------------------------------------------------------------- windows

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)")


def _heading(lines: list[str], upto: int, max_level: int = 6) -> str:
    for i in range(min(upto, len(lines) - 1), -1, -1):
        m = _HEADING.match(lines[i].lstrip())
        if m and len(m.group(1)) <= max_level:
            return unicodedata.normalize("NFKC", m.group(2)).strip()
    return ""


def windows(lines: list[str], hit_lines: list[int]) -> list[dict]:
    """Up to MAX_WINDOWS windows around the first hit lines (1-based) of a file: a window is
    the hit line with WINDOW_BEFORE lines above and WINDOW_AFTER below, windows that touch are
    one. Each is {"text", "hit" (the first matching line), "heading" (nearest heading above it, any
    level), "top" (nearest H1/H2 heading above it)}."""
    spans: list[list[int]] = []
    for ln in hit_lines[:HIT_LINES]:
        a, b = max(0, ln - 1 - WINDOW_BEFORE), min(len(lines), ln + WINDOW_AFTER)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b, ln - 1])
    out = []
    for a, b, first in spans[:MAX_WINDOWS]:
        out.append({"text": "\n".join(x.rstrip() for x in lines[a:b] if x.strip()),
                    "hit": lines[first].strip() if first < len(lines) else "",
                    "heading": _heading(lines, first), "top": _heading(lines, first, 2)})
    return out


# --------------------------------------------------------------------------- candidates

def candidates(corpus: str, root: str | Path, terms: list[str], hits: dict[str, dict],
               accept: Callable[[str], dict | None], limit: int = MAX_UNITS) -> list[dict]:
    """Candidates for the best `limit` files of a scan. `accept(file)` returns what is known
    about a file that may be shown ({"title", "folder"?, "raw"?}) or None to drop it. Every
    candidate carries `n_terms` (distinct terms its file matched) and `matched` (their text)."""
    out: list[dict] = []
    for f in best_units(hits, limit):
        info = accept(f)
        if info is None:
            continue
        try:
            lines = (Path(root) / f).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        d = hits[f]
        matched = [terms[i] for i in sorted(d["terms"])]
        for w in windows(lines, d["lines"]):
            section = w["heading"] or info.get("title", "")
            c = {"corpus": corpus, "file": f, "title": info.get("title", ""), "section": section,
                 "pages": "", "text": w["text"], "hit": w["hit"], "rrf": 0.0, "hits": {}, "n_hits": 0,
                 "lex": True, "n_terms": len(d["terms"]), "matched": matched, "raw": info.get("raw", {})}
            if corpus == "vault":
                top = w["top"]
                c["key"] = ("vault", f, section, "lex")
                c["unit"] = ("vault", f, top)
                c["folder"] = info.get("folder", "")
            else:
                c["key"] = (corpus, f, section, "lex")
                c["unit"] = (corpus, f)
            out.append(c)
    return out
