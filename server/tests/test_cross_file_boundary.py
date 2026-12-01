"""A sentence over a page break must be cited with every printed page it is on.

Fixture and checks live in eval/boundary_check.py (also run by the nightly smoke check).
Pure: no index, Ollama or GPU.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boundary_check as B  # noqa: E402
import provenance as P  # noqa: E402


@pytest.fixture(scope="module")
def passages(tmp_path_factory):
    return B.build_passages(tmp_path_factory.mktemp("boundary"))


def test_cite_location_prints_a_span_as_a_range():
    r = {"page_start": 12, "page_end": 13, "printed_page_start": "2", "printed_page_end": "3"}
    assert P.cite_location(r) == ["p.2-3", "PDF p.12-13"]
    assert P.cite_location({"page_start": 12, "page_end": 12}) == ["PDF p.12"]
    assert P.cite_location({}) == []
    assert B._cited_printed_pages(["p.2-3", "PDF p.12-13"]) == {"2", "3"}
    assert B._cited_printed_pages(["p.xii"]) == {"xii"}


def test_sentence_over_a_page_break_inside_one_file_cites_both_pages(passages):
    halves, pages, _ = B.CASES["within_file"]
    ok, msg = B.check_case(passages, halves, pages)
    assert ok, msg


@pytest.mark.xfail(strict=True, reason=(
    "Known: chapter files are chunked one by one, so a sentence that runs from the end of "
    "one file into the next is split into two passages, each citing only its own printed "
    "page. Fix belongs in the converter's split point or a cross-file stitch; see CHANGELOG."))
def test_sentence_over_a_chapter_file_boundary_cites_both_pages(passages):
    halves, pages, _ = B.CASES["cross_file"]
    ok, msg = B.check_case(passages, halves, pages)
    assert ok, msg


def test_why_it_fails_today_the_second_half_cites_page_3_only(passages):
    """Pins the mechanism the xfail above describes (so the check is not failing vacuously)."""
    halves, pages, _ = B.CASES["cross_file"]
    second = [p for p in passages if B._norm(halves[1]) in p["text"]]
    assert second and all(p["cited"] == {"3"} for p in second)


def test_run_checks_reports_the_known_failure_as_xfail():
    res = {r["name"]: r["status"] for r in B.run_checks()}
    assert res == {"within_file": "pass", "cross_file": "xfail"}


def test_nightly_smoke_runs_the_check_and_does_not_fail_on_the_known_failure(tmp_path, capsys):
    import smoke
    q = tmp_path / "q.json"
    q.write_text("[]", encoding="utf-8")
    assert smoke.main(["--queries", str(q)]) == 0
    out = capsys.readouterr().out
    assert "[smoke] OK   boundary within_file" in out
    assert "[smoke] XFAIL boundary cross_file" in out
    assert "1/2 passed, 1 known failure(s)" in out
    assert smoke.main(["--queries", str(q), "--no-boundary-check"]) == 0
    assert "boundary" not in capsys.readouterr().out
