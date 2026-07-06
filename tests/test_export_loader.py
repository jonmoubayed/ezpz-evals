"""load_export: inverse of SqliteStore.export, via a JSON file."""
from __future__ import annotations

import json

import pytest

from ezpz.core.result import ExtractionResult, FieldValue, ResultStatus
from ezpz.core.run import PipelineConfig, Run, RunStatus
from ezpz.core.score import FieldScore
from ezpz.store.sqlite import SqliteStore, load_export


def test_round_trip(tmp_path):
    store = SqliteStore(str(tmp_path / "db.sqlite"))
    store.init_db()
    pc = PipelineConfig(adapter="fake", config={"label": "x"})
    store.save_run(Run(run_id="r1", dataset_ref="d@1", task_ref="t@1",
                       pipelines=[pc], scorers=[], status=RunStatus.COMPLETE))
    store.save_result("r1", ExtractionResult(doc_id="d1", pipeline_id=pc.config_hash,
                                       status=ResultStatus.OK,
                                       fields={"a": FieldValue(value="v")}))
    store.save_scores("r1", [FieldScore(doc_id="d1", pipeline_id=pc.config_hash, field="a",
                                scorer="exact", value=1.0, passed=True)])
    out = tmp_path / "baseline.json"
    out.write_text(json.dumps(store.export("r1")))
    loaded = load_export(str(out))
    assert loaded["run"].run_id == "r1"
    assert loaded["results"][0].fields["a"].value == "v"
    assert loaded["scores"][0].passed is True


def test_rejects_non_export_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"foo": 1}))
    with pytest.raises(ValueError, match="not an ezpz export"):
        load_export(str(bad))
