"""ezpz gate end-to-end with the fake adapter: report-only, pass, floor-fail, budget refusal."""
from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from ezpz.cli.main import app

runner = CliRunner()
REPO = Path(__file__).resolve().parents[1]
SMOKE = str(REPO / "examples" / "experiments" / "fake_smoke.yaml")


def test_report_only_without_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # isolate the store — no EZPZ_DB; SqliteStore lands in cwd/.ezpz
    result = runner.invoke(app, ["gate", SMOKE, "--json",
                                 "--baseline", str(tmp_path / "missing.json")])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output.strip().splitlines()[-1])
    assert payload["mode"] == "report-only"


def test_gate_pass_and_fail_against_promoted_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = runner.invoke(app, ["gate", SMOKE, "--json",
                                "--baseline", str(tmp_path / "missing.json")])
    assert first.exit_code == 0, first.output
    run_id = json.loads(first.output.strip().splitlines()[-1])["run_id"]
    base = tmp_path / "baseline.json"
    promoted = runner.invoke(app, ["baseline", "promote", run_id, "--out", str(base)])
    assert promoted.exit_code == 0, promoted.output
    # identical re-run vs its own baseline: delta 0 -> pass
    second = runner.invoke(app, ["gate", SMOKE, "--json", "--baseline", str(base),
                                 "--max-regression", "0.05"])
    assert second.exit_code == 0, second.output
    # absolute floor above any real accuracy -> exit 2
    third = runner.invoke(app, ["gate", SMOKE, "--json", "--baseline", str(base),
                                 "--fail-under", "1.01"])
    assert third.exit_code == 2


def test_budget_refusal_exits_3(tmp_path, monkeypatch):
    # fake_smoke's estimate is $0.00; a negative budget makes estimate > budget deterministically.
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["gate", SMOKE, "--json", "--budget-usd", "-1",
                                 "--baseline", str(tmp_path / "missing.json")])
    assert result.exit_code == 3
    payload = json.loads(result.output.strip().splitlines()[-1])
    assert payload["no_verdict"] == "budget"


def test_corrupt_baseline_exits_3(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "baseline.json"
    bad.write_text('{"not": "an export"}')
    result = runner.invoke(app, ["gate", SMOKE, "--json", "--baseline", str(bad)])
    assert result.exit_code == 3
    payload = json.loads(result.output.strip().splitlines()[-1])
    assert payload["no_verdict"] == "bad_baseline"


def test_unparseable_baseline_exits_3(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "baseline.json"
    bad.write_text("{{{not json")
    result = runner.invoke(app, ["gate", SMOKE, "--json", "--baseline", str(bad)])
    assert result.exit_code == 3
