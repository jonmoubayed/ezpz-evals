"""gate_verdict: absolute floor + noise-aware regression gate."""
from __future__ import annotations

from ezpz.core.score import FieldScore
from ezpz.engine.gate import gate_verdict


def _scores(pid: str, passes: list[bool]) -> list[FieldScore]:
    return [FieldScore(doc_id=f"d{i}", pipeline_id=pid, field="a", scorer="exact",
                       value=1.0 if p else 0.0, passed=p) for i, p in enumerate(passes)]


def test_report_only_when_no_baseline():
    v = gate_verdict({"p1": {"accuracy": 0.9}}, _scores("p1", [True] * 9 + [False]),
                     [], fail_under=None, max_regression=None)
    assert v["mode"] == "report-only" and v["pass"] is True


def test_floor_failure():
    v = gate_verdict({"p1": {"accuracy": 0.5}}, _scores("p1", [True, False]),
                     [], fail_under=0.8, max_regression=None)
    assert v["pass"] is False
    assert any("below" in f for f in v["failures"])


def test_regression_within_noise_passes():
    cur = _scores("p1", [True, False])          # tiny n -> CI straddles 0
    base = _scores("p1", [True, True])
    v = gate_verdict({"p1": {"accuracy": 0.5}}, cur, base,
                     fail_under=None, max_regression=0.05)
    assert v["pass"] is True
    assert v["pipelines"]["p1"]["within_noise"] is True


def test_real_regression_fails():
    cur = _scores("p1", [False] * 40)
    base = _scores("p1", [True] * 40)
    v = gate_verdict({"p1": {"accuracy": 0.0}}, cur, base,
                     fail_under=None, max_regression=0.05)
    assert v["pass"] is False
    assert v["pipelines"]["p1"]["regression_failed"] is True


def test_new_pipeline_without_baseline_counterpart_is_report_only():
    cur = _scores("p2", [True])
    base = _scores("p1", [True])
    v = gate_verdict({"p2": {"accuracy": 1.0}}, cur, base,
                     fail_under=None, max_regression=0.05)
    assert v["pass"] is True
    assert v["pipelines"]["p2"]["no_baseline"] is True
