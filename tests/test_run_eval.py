"""Evaluation runner: filter scoring against gold, and reading the judge's verdict."""

import sys
from pathlib import Path

import duckdb
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))
import run_eval  # noqa: E402

B737 = {"where": {"aircraft_family": ["B737"]}}
QUERY = {"gold_filter": B737, "filter_scored": True}


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE reports (acn BIGINT, year BIGINT, aircraft_family VARCHAR, human_factors VARCHAR[])")
    con.execute("CREATE TABLE narratives (acn BIGINT, part BIGINT, text VARCHAR)")
    con.executemany("INSERT INTO reports VALUES (?, ?, ?, ?)", [
        (1, 2019, "B737", ["Fatigue"]), (2, 2023, "B737", []), (3, 2023, "A320 family", ["Fatigue"]),
    ])
    return con


def generated(*specs, counts):
    return {"status": "ok", "filters": list(specs), "counts": counts}


def test_overlap_of_two_empty_sets_is_a_match():
    assert run_eval.overlap([], []) == {"jaccard": 1.0, "gold_recall": 1.0, "exact": True}
    assert run_eval.overlap([1, 2, 3], [2, 3, 4]) == {"jaccard": 0.5, "gold_recall": 2 / 3, "exact": False}


def test_same_reports_from_a_different_spec_match(con):
    score = run_eval.score_filter(QUERY, generated({"acn": [1, 2]}, counts=[2]), con)
    assert score["matched"] and score["jaccard"] == 1.0 and score["gold_counts"] == [2]


def test_narrower_filter_is_scored_by_overlap(con):
    score = run_eval.score_filter(QUERY, generated(B737 | {"year_min": 2023}, counts=[1]), con)
    assert not score["matched"] and score["jaccard"] == 0.5 and score["gold_recall"] == 0.5


def test_missing_grouping_is_not_a_match(con):
    query = {"gold_filter": B737 | {"group_by": "human_factors"}, "filter_scored": True}
    score = run_eval.score_filter(query, generated(B737, counts=[2]), con)
    assert score["same_reports"] and not score["group_by_ok"] and not score["matched"]


def test_best_alternative_is_used_and_a_missing_side_scores_zero(con):
    query = {"gold_filter": [{"year_min": 2019, "year_max": 2019}, {"year_min": 2023, "year_max": 2023}],
             "gold_filter_alternatives": [[{"acn": [3]}, {"acn": [1]}]], "filter_scored": True}
    score = run_eval.score_filter(query, generated({"acn": [3]}, {"acn": [1]}, counts=[1, 1]), con)
    assert score["matched"] and score["option"] == 1
    one_side = run_eval.score_filter(query, generated({"acn": [1]}, counts=[1]), con)
    assert not one_side["matched"] and one_side["jaccard"] == 0.5


def test_no_valid_filter_scores_zero(con):
    score = run_eval.score_filter(QUERY, {"status": "invalid", "filters": None, "counts": []}, con)
    assert not score["matched"] and score["jaccard"] == 0.0


def test_expected_empty_result_matches_only_a_filter_that_finds_nothing(con):
    query = {"gold_filter": None, "filter_scored": True}
    assert run_eval.score_filter(query, generated({"acn": [99]}, counts=[0]), con)["matched"]
    assert not run_eval.score_filter(query, generated(B737, counts=[2]), con)["matched"]
    assert not run_eval.score_filter(query, {"status": "no_call", "filters": None, "counts": []}, con)["matched"]


def test_unscored_query_without_gold_has_no_score(con):
    assert run_eval.score_filter({"gold_filter": None, "filter_scored": False}, generated(B737, counts=[2]), con) is None


def test_parse_verdict_reads_json_inside_text():
    assert run_eval.parse_verdict('Here: {"verdict": "partial", "reason": "No caveat."}') == {
        "verdict": "partial", "reason": "No caveat."}
    assert run_eval.parse_verdict("I think it passes.")["verdict"] == "unreadable"
