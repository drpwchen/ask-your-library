"""Page-boundary check: does a sentence that runs over a page break keep every printed page?

A definition can start on the last page of one chapter file and end on the first page of
the next. The converter must either keep the sentence in one passage, or the passage must
carry both printed page labels; the answer has to cite every printed page it used, not
just the page a passage starts on.

This builds a two-file book in a temporary folder (nothing from your corpus), chunks it
with the indexer's own chunker, renders each passage's citation the way textbook_search
prints it, and checks two sentences:

* ``within_file`` — runs over a page marker inside one chapter file. Must pass.
* ``cross_file`` — starts at the end of chapter 1 and ends at the top of chapter 2.
  KNOWN FAILURE: each file is chunked on its own, so the sentence is split into two
  passages and each cites only its own page. Reported as ``xfail`` until that changes;
  if it starts passing it is reported as ``xpass`` so the mark can be removed.

A passage that holds any part of a sentence passes only if its citation covers every
printed page the sentence is on.

Stdlib only (plus server/textbook_chunker, provenance, table_units): no index, Ollama or GPU.

    python eval/boundary_check.py          # exit 1 only if a must-pass check fails

``eval/smoke.py`` runs it each night; ``server/tests/test_cross_file_boundary.py`` runs
the same checks under pytest.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

import textbook_chunker as C  # noqa: E402
import provenance as P  # noqa: E402

BOOK = "Fixture_Boundary-Book_1e_2020"
# PDF page -> printed page: printed = PDF - 10, so the two numbers can't be confused.
LABELS = {str(p): str(p - 10) for p in range(11, 17)}

FILLER = ("Tendons transmit muscle force to bone and adapt to the load placed on them. "
          "Their healing is slow because the blood supply is poor. ") * 6

WITHIN = ("The enthesis is the site where a tendon",
          "inserts into bone through a zone of fibrocartilage.")
CROSS = ("The paratenon gap is defined as the band of",
         "loose areolar tissue between the tendon proper and its sheath.")

CH1 = ("<!-- page 11 -->\n"
       "## Tendon structure\n\n"
       f"{FILLER}\n\n"
       f"{WITHIN[0]}\n"
       "<!-- page 12 -->\n"
       f"{WITHIN[1]} {FILLER}\n\n"
       f"{CROSS[0]}\n")
CH2 = ("<!-- page 13 -->\n"
       f"{CROSS[1]}\n\n"
       "## Ligaments\n\n"
       f"{FILLER}\n")

MANIFEST = {
    "schema": 1, "book": BOOK, "source_pdf": f"{BOOK}.pdf", "split_method": "bookmarks",
    "page_labels": LABELS, "page_confidence": "printed",
    "files": [
        {"file": "ch01_Tendons.md", "seq": 1, "chapter_number": 1, "title": "Tendons",
         "pdf_page_start": 11, "pdf_page_end": 12, "kind": "body"},
        {"file": "ch02_Ligaments.md", "seq": 2, "chapter_number": 2, "title": "Ligaments",
         "pdf_page_start": 13, "pdf_page_end": 13, "kind": "body"},
    ],
}

# name -> (sentence halves, printed pages the sentence is on, known failure?)
CASES = {
    "within_file": (WITHIN, {"1", "2"}, False),
    "cross_file": (CROSS, {"2", "3"}, True),
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _cited_printed_pages(loc: list[str]) -> set[str]:
    """Printed pages a citation names: "p.2-3" -> {"2", "3"}; PDF pages are ignored."""
    for part in loc:
        m = re.fullmatch(r"p\.(\S+?)(?:-(\S+))?", part)
        if not m:
            continue
        a, b = m.group(1), m.group(2) or m.group(1)
        if a.isdigit() and b.isdigit():
            return {str(i) for i in range(int(a), int(b) + 1)}
        return {a, b}
    return set()


def build_passages(root: Path) -> list[dict]:
    """Write the fixture book under ``root`` and chunk it; one dict per passage."""
    book = root / BOOK
    book.mkdir(parents=True, exist_ok=True)
    (book / "_manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    (book / "ch01_Tendons.md").write_text(CH1, encoding="utf-8")
    (book / "ch02_Ligaments.md").write_text(CH2, encoding="utf-8")
    manifest = P.load_manifest(book)
    out = []
    for entry in MANIFEST["files"]:
        name = entry["file"]
        ctx = C.FileContext(book=BOOK, rel_file=f"{BOOK}/{name}", chapter=entry["title"],
                            manifest=manifest, manifest_rel=name, file_kind="body",
                            chapter_number=entry["chapter_number"])
        _, children, _ = C.chunk_file((book / name).read_text(encoding="utf-8"), ctx,
                                      tok=C.whitespace_tok())
        for k in children:
            loc = P.cite_location(k)
            out.append({"file": name, "text": _norm(k["core_text"]), "citation": " · ".join(loc),
                        "cited": _cited_printed_pages(loc)})
    return out


def check_case(passages: list[dict], halves: tuple[str, str], pages: set[str]) -> tuple[bool, str]:
    """(passed, evidence). Every passage holding part of the sentence must cite all its pages."""
    head, tail = _norm(halves[0]), _norm(halves[1])
    touching = [p for p in passages if head in p["text"] or tail in p["text"]]
    if not touching:
        return False, "no passage holds the sentence"
    bad, desc = [], []
    for p in touching:
        whole = f"{head} {tail}" in p["text"]
        part = "whole sentence" if whole else ("first half" if head in p["text"] else "second half")
        desc.append(f"{p['file']} [{p['citation']}] {part}")
        if not pages <= p["cited"]:
            bad.append(p)
    want = "p." + "+".join(sorted(pages, key=int))
    msg = f"needs {want}; " + "; ".join(desc)
    return not bad, msg


def run_checks(root: Path | None = None) -> list[dict]:
    """One dict per case: name, status (pass/fail/xfail/xpass), message."""
    if root is None:
        with tempfile.TemporaryDirectory(prefix="boundary_check_") as d:
            return run_checks(Path(d))
    passages = build_passages(root)
    results = []
    for name, (halves, pages, known) in CASES.items():
        ok, msg = check_case(passages, halves, pages)
        status = ("xpass" if ok else "xfail") if known else ("pass" if ok else "fail")
        results.append({"name": name, "status": status, "message": msg})
    return results


def main() -> int:
    results = run_checks()
    for r in results:
        print(f"[boundary] {r['status'].upper():5} {r['name']}: {r['message']}")
    fails = sum(r["status"] == "fail" for r in results)
    print(f"[boundary] {len(results) - fails}/{len(results)} as expected"
          + (" (xfail = known failure, see docstring)" if any(r["status"] == "xfail" for r in results) else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
