"""/api/thresholds view-model + route."""
from __future__ import annotations

from ezpz.core.result import ExtractionResult, FieldValue, ResultStatus
from ezpz.core.run import PipelineConfig, Run, RunStatus
from ezpz.core.score import FieldScore
from ezpz.store.sqlite import SqliteStore
from ezpz.ui import data as D
from ezpz.ui.server import api_route


def _seed(tmp_path):
    store = SqliteStore(str(tmp_path / "db.sqlite"))
    store.init_db()
    pc = PipelineConfig(adapter="fake", config={"label": "conf"})
    pid = pc.config_hash
    store.save_run(Run(run_id="r1", dataset_ref="d@1", task_ref="t@1",
                       pipelines=[pc], scorers=[], status=RunStatus.COMPLETE))
    scores = []
    for i, (conf, passed) in enumerate([(0.9, True), (0.8, True), (0.5, False)]):
        store.save_result(
            "r1",
            ExtractionResult(
                doc_id=f"d{i}", pipeline_id=pid, status=ResultStatus.OK,
                fields={"a": FieldValue(value="x", confidence=conf)}))
        scores.append(FieldScore(doc_id=f"d{i}", pipeline_id=pid, field="a",
                                 scorer="exact", value=1.0 if passed else 0.0,
                                 passed=passed))
    store.save_scores("r1", scores)
    return store


def test_thresholds_view_model(tmp_path):
    store = _seed(tmp_path)
    out = D.thresholds(store, "r1", target=0.99)
    assert out["target"] == 0.99
    p = out["pipelines"][0]
    assert p["pipeline"] == "conf"
    assert p["rec"]["threshold"] == 0.8
    assert len(p["sweep"]) == 3


def test_thresholds_route(tmp_path):
    store = _seed(tmp_path)
    status, payload = api_route(store, "/api/thresholds", {"run": "r1", "target": "0.99"})
    assert status == 200
    assert payload["run"] == "r1"
    assert payload["pipelines"][0]["rec"]["threshold"] == 0.8


def test_thresholds_route_bad_target(tmp_path):
    store = _seed(tmp_path)
    status, payload = api_route(store, "/api/thresholds", {"run": "r1", "target": "abc"})
    assert status == 400
