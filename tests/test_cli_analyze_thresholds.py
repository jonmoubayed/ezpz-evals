"""ezpz analyze --target-precision prints the automation-threshold section."""
from __future__ import annotations

from typer.testing import CliRunner

from ezpz.cli.main import app
from ezpz.core.result import ExtractionResult, FieldValue, ResultStatus
from ezpz.core.run import PipelineConfig, Run, RunStatus
from ezpz.core.score import FieldScore
from ezpz.store.sqlite import SqliteStore

runner = CliRunner()


def _seed(tmp_path) -> None:
    store = SqliteStore(str(tmp_path / ".ezpz" / "ezpz.sqlite"))
    store.init_db()
    pc = PipelineConfig(adapter="fake", config={"label": "conf"})
    pid = pc.config_hash
    run = Run(run_id="r1", dataset_ref="d@1", task_ref="t@1", pipelines=[pc],
              scorers=[], status=RunStatus.COMPLETE)
    store.save_run(run)
    scores = []
    for i, (conf, passed) in enumerate([(0.9, True), (0.8, True), (0.5, False)]):
        store.save_result("r1", ExtractionResult(
            doc_id=f"d{i}", pipeline_id=pid, status=ResultStatus.OK,
            fields={"a": FieldValue(value="x", confidence=conf)}))
        scores.append(FieldScore(doc_id=f"d{i}", pipeline_id=pid, field="a",
                                  scorer="exact", value=1.0 if passed else 0.0,
                                  passed=passed))
    store.save_scores("r1", scores)


def test_analyze_prints_threshold_section(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    result = runner.invoke(app, ["analyze", "r1", "--target-precision", "0.99"])
    assert result.exit_code == 0, result.output
    assert "automation" in result.output.lower()
    assert "0.8" in result.output          # the recommended threshold
