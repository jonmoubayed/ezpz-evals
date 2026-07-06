"""threshold_sweep + recommend_threshold: pure functions over (FieldScore, ExtractionResult)."""
from __future__ import annotations

from ezpz.core.result import ExtractionResult, FieldValue, ResultStatus
from ezpz.core.score import FieldScore
from ezpz.engine.aggregate import recommend_threshold, threshold_sweep


def _cell(doc: str, pid: str, field: str, conf: float | None, passed: bool):
    """One (result-field, score) pair for a single cell."""
    r = ExtractionResult(
        doc_id=doc, pipeline_id=pid, status=ResultStatus.OK,
        fields={field: FieldValue(value="x", confidence=conf)},
    )
    s = FieldScore(doc_id=doc, pipeline_id=pid, field=field, scorer="exact",
                   value=1.0 if passed else 0.0, passed=passed)
    return r, s


def _mk(cells):
    results = [c[0] for c in cells]
    scores = [c[1] for c in cells]
    return scores, results


def test_sweep_points_are_ascending_and_correct():
    # p1: conf .9 pass, .8 pass, .5 fail  -> thresholds [.5,.8,.9]
    scores, results = _mk([
        _cell("d1", "p1", "a", 0.9, True),
        _cell("d2", "p1", "a", 0.8, True),
        _cell("d3", "p1", "a", 0.5, False),
    ])
    sweep = threshold_sweep(scores, results)["p1"]
    assert [pt["threshold"] for pt in sweep] == [0.5, 0.8, 0.9]
    assert sweep[0] == {"threshold": 0.5, "automation_rate": 1.0, "precision": round(2 / 3, 4), "n": 3}
    assert sweep[1] == {"threshold": 0.8, "automation_rate": round(2 / 3, 4), "precision": 1.0, "n": 2}
    assert sweep[2] == {"threshold": 0.9, "automation_rate": round(1 / 3, 4), "precision": 1.0, "n": 1}


def test_recommend_picks_lowest_threshold_meeting_target():
    scores, results = _mk([
        _cell("d1", "p1", "a", 0.9, True),
        _cell("d2", "p1", "a", 0.8, True),
        _cell("d3", "p1", "a", 0.5, False),
    ])
    rec = recommend_threshold(scores, results, target_precision=0.99, min_n=1)["p1"]
    assert rec["threshold"] == 0.8          # lowest t with precision >= .99
    assert rec["automation_rate"] == round(2 / 3, 4)
    assert rec["precision"] == 1.0
    assert rec["n"] == 2
    assert "ci_low" in rec and "ci_high" in rec
    assert rec["target"] == 0.99


def test_recommend_unreachable_target_returns_null_with_best():
    scores, results = _mk([
        _cell("d1", "p1", "a", 0.9, True),
        _cell("d2", "p1", "a", 0.9, False),   # ties at every threshold: precision .5
    ])
    rec = recommend_threshold(scores, results, target_precision=0.99, min_n=1)["p1"]
    assert rec["threshold"] is None
    assert rec["best"]["precision"] == 0.5
    assert rec["n"] == 2


def test_no_confidence_pipeline_reports_n0():
    scores, results = _mk([_cell("d1", "p1", "a", None, True)])
    rec = recommend_threshold(scores, results, min_n=1)
    assert rec["p1"] == {"n": 0}
    assert threshold_sweep(scores, results) == {}


def test_per_field_breakdown_flags_low_n():
    cells = [_cell(f"d{i}", "p1", "a", 0.9, True) for i in range(3)]
    cells += [_cell(f"e{i}", "p1", "b", 0.9, True) for i in range(1)]
    scores, results = _mk(cells)
    rec = recommend_threshold(scores, results, target_precision=0.5, min_n=3)["p1"]
    by_field = {pf["field"]: pf for pf in rec["per_field"]}
    assert by_field["a"]["threshold"] == 0.9          # n=3 >= min_n: recommended
    assert by_field["b"] == {"field": "b", "n": 1, "unreliable": True}
    assert any("b" in w for w in rec["warnings"])
