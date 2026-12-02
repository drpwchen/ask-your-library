"""broad_search grading: an optional command grades the list 0-3 before it is returned; units
below the keep line are dropped, skip-folder vault notes are never sent, every failure is soft."""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("VAULT_PATH", tempfile.mkdtemp(prefix="vsearch_test_vault_"))

import broad_search as BS  # noqa: E402


def _unit(corpus, name, text="body text of the passage", **kw):
    return {"corpus": corpus, "key": (corpus, name), "unit": (corpus, name), "file": f"{name}.md",
            "title": name, "section": kw.pop("section", "S"), "pages": "", "text": text, "hit": "",
            "n_hits": 1, "hits": {0: 1}, "raw": {}, **kw}


def _grader(grades: dict, log: Path | None = None, extra: str = "") -> str:
    """A grade command that prints the given grade per passage title and records its stdin."""
    p = Path(tempfile.mkdtemp(prefix="vsearch_gr_")) / "gr.py"
    p.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.buffer.read().decode('utf-8'))\n"
        + (f"open({str(log)!r}, 'w', encoding='utf-8').write(json.dumps(req, ensure_ascii=False))\n" if log else "")
        + f"G = {grades!r}\n"
        + extra
        + "out = []\n"
          "for p in req['passages']:\n"
          "    for name, g in G.items():\n"
          "        if p['text'].split(chr(10))[0].endswith(' ' + name + ' · S'):\n"
          "            out.append({'id': p['id'], 'g': g})\n"
          "print(json.dumps(out))\n", encoding="utf-8")
    return f'"{sys.executable}" "{p}"'


def test_grades_follow_the_command_and_skip_folders_are_never_sent():
    log = Path(tempfile.mkdtemp()) / "stdin.json"
    units = [_unit("textbook", "a"), _unit("vault", "b", folder="57Clinic", file="57Clinic/b.md"),
             _unit("vault", "c", folder="52Medicine"), _unit("lecture", "d")]
    units[1]["file"] = "57Clinic/b.md"
    grades, note = BS.grade("Q?", units, _grader({"a": 3, "c": 1, "d": 2, "b": 3}, log), 30, ["57Clinic"])
    assert note is None
    assert grades == [3, None, 1, 2]
    sent = json.loads(log.read_text(encoding="utf-8"))
    assert sent["question"] == "Q?"
    assert len(sent["passages"]) == 3
    assert "57Clinic" not in json.dumps(sent, ensure_ascii=False)


def test_skip_matches_folder_prefixes_only():
    assert BS.skipped({"corpus": "vault", "file": "57Clinic/x.md"}, ["57Clinic"])
    assert BS.skipped({"corpus": "vault", "file": "57Clinic\\x.md"}, ["57Clinic"])
    assert not BS.skipped({"corpus": "vault", "file": "57Clinical-notes/x.md"}, ["57Clinic"])
    assert not BS.skipped({"corpus": "textbook", "file": "57Clinic/x.md"}, ["57Clinic"])


def test_keep_line_drops_low_grades_and_keeps_ungraded():
    units = [_unit("textbook", n) for n in "abcd"]
    kept, dropped = BS.keep_graded(units, [3, 1, None, 2], 2)
    assert [u["title"] for u in kept] == ["a", "c", "d"]
    assert dropped == 1
    assert [u["grade"] for u in kept] == [3, None, 2]


def test_grade_failures_are_soft():
    units = [_unit("textbook", "a")]
    script = Path(tempfile.mkdtemp()) / "x.py"
    for body, want in (("import sys\nsys.exit(4)\n", "exited 4"), ("print('nope')\n", "no JSON"),
                       ("print('[]')\n", "graded no passage"), ("import time\ntime.sleep(20)\n", "timed out")):
        script.write_text(body, encoding="utf-8")
        grades, note = BS.grade("q", units, f'"{sys.executable}" "{script}"', 2)
        assert grades == [None] and want in note
    grades, note = BS.grade("q", units, "definitely-not-a-program-xyz", 5)
    assert grades == [None] and "failed to start" in note


def test_grade_text_carries_location_also_and_the_match():
    u = _unit("textbook", "Book", text="head line\nfiller\nTHE MATCHED PASSAGE is here and long enough",
              hit="THE MATCHED PASSAGE is here and long enough", also=["S2 p.4"], pages="p.3")
    t = BS.grade_text(u, 200)
    assert t.startswith("[textbook] Book · S · p.3")
    assert "also in this file: S2 p.4" in t
    assert "THE MATCHED PASSAGE" in t


def test_render_marks_grades_and_shortens_low_grade_excerpts():
    long = "word " * 200
    units = [dict(_unit("textbook", "top", text=long), grade=3, also=["x", "y", "z"]),
             dict(_unit("textbook", "mid", text=long), grade=2, also=["x", "y", "z"]),
             dict(_unit("vault", "kept", text=long), grade=None)]
    out = {"results": units, "notes": [], "per_corpus": {"textbook": {}}, "reranked": True, "n_candidates": 3}
    text = BS.render("q", ["q"], out, excerpt_chars=300)
    blocks = text.split("\n\n")[1:]
    top, mid, kept = [b for b in blocks if b[:2] in ("1.", "2.", "3.")]
    assert "grade 3" in top and "grade 2" in mid and "not graded" in kept
    assert len(mid) < len(top)
    assert "also in this file: x; y; +1 more" in mid
    assert "also in this file: x; y; z" in top


def test_example_grade_script_prompt_and_parser():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
    import grade_passages_anthropic as GP
    p = GP.build_prompt("Q?", ["one", "two"])
    assert "[1] one" in p and "[2] two" in p and "Q?" in p
    assert GP.parse('ok [{"id": 1, "g": 3}, {"id": 2, "g": 9}]', 3) == [3, None, None]
    assert GP.parse("no json", 2) == [None, None]


# ----------------------------------------------------------------- the tool, end to end (no index)
try:
    import mcp_server as M
except ImportError:  # lancedb / ollama not installed
    M = None


if M is not None:

    def _wire(monkeypatch, grade_cmd):
        def tb(args, ctx=None, corpus="textbook"):
            return [{"file": f"{corpus}{i}.md", "book": f"{corpus}{i}", "section_path": "S", "parent_id": f"{corpus}{i}",
                     "parent_text": f"{corpus} passage {i} " * 20, "text": f"{corpus} passage {i}",
                     "page_start": 0, "page_end": 0, "meta": {}} for i in range(3)]

        def vault(args, ctx=None):
            return {"results": [{"note": "secret", "file": "57Clinic/secret.md", "folder": "57Clinic",
                                 "section": "S", "excerpt": "patient text " * 20}]}
        monkeypatch.setattr(M, "_textbook_search_v2_raw", tb)
        monkeypatch.setattr(M, "_vault_search_raw", vault)
        monkeypatch.setattr(M, "lecture_enabled", lambda: False)
        monkeypatch.setattr(M, "textbook_corpus_root", lambda *a, **k: "")
        monkeypatch.setattr(M.RR, "enabled", lambda: False)
        monkeypatch.setattr(M, "BROAD_REWRITE_CMD", "")
        monkeypatch.setattr(M, "GRADE_CMD", grade_cmd)
        monkeypatch.setattr(M, "GRADE_SKIP", ["57Clinic"])
        monkeypatch.setattr(M, "VAULT_PATH", Path(tempfile.mkdtemp()))

    def test_broad_search_drops_what_the_grader_rejects(monkeypatch):
        log = Path(tempfile.mkdtemp()) / "stdin.json"
        _wire(monkeypatch, _grader({"textbook0": 3, "textbook1": 0, "textbook2": 2}, log))
        text = M._broad_search({"question": "q", "corpora": ["textbook", "vault"]})
        assert "textbook0" in text and "textbook2" in text and "textbook1" not in text
        assert "secret" in text and "not graded" in text          # skip folder: kept, never sent
        assert "patient" not in log.read_text(encoding="utf-8")
        assert "graded: kept 3 of the top 4" in text

    def test_broad_search_without_grader_or_with_a_broken_one_is_unfiltered(monkeypatch):
        _wire(monkeypatch, "")
        plain = M._broad_search({"question": "q", "corpora": ["textbook"]})
        assert all(f"textbook{i}" in plain for i in range(3)) and "graded" not in plain
        _wire(monkeypatch, "definitely-not-a-program-xyz")
        broken = M._broad_search({"question": "q", "corpora": ["textbook"]})
        assert all(f"textbook{i}" in broken for i in range(3)) and "not graded: grade command failed" in broken
        _wire(monkeypatch, _grader({"textbook1": 0}))
        off = M._broad_search({"question": "q", "corpora": ["textbook"], "grade": False})
        assert "textbook1" in off


def test_graded_entries_drop_the_matched_terms_line():
    base = dict(_unit("textbook", "a"), matched=["alpha", "beta"], n_terms=2)
    out = {"results": [dict(base, grade=3)], "notes": [], "per_corpus": {"textbook": {}}, "reranked": True,
           "n_candidates": 1}
    assert "matched: alpha" not in BS.render("q", ["q"], out)
    out["results"] = [base]                                    # ungraded list: unchanged
    assert "matched: alpha" in BS.render("q", ["q"], out)
