"""`ezpz data` CLI: config discovery, error translation, and a push->list->pull round trip."""
import shutil

import pytest
from typer.testing import CliRunner

from ezpz.cli.main import app

runner = CliRunner()

RCLONE = shutil.which("rclone") is not None


def _project(tmp_path, name="invoices_v1"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "ezpz.yaml").write_text(
        "data:\n"
        '  endpoint: "http://unused.local"\n'
        '  bucket: "unused"\n'
    )
    ds = tmp_path / "datasets" / name
    (ds / "docs").mkdir(parents=True)
    (ds / "docs" / "inv-001.txt").write_text("inv-001 total 42")
    (ds / "manifest.jsonl").write_text('{"slug":"inv-001","path":"docs/inv-001.txt"}\n')
    return tmp_path


def _set_env(monkeypatch):
    monkeypatch.setenv("EZPZ_DATA_ACCESS_KEY", "AK")
    monkeypatch.setenv("EZPZ_DATA_SECRET_KEY", "SK")
    monkeypatch.setenv("EZPZ_DATA_PASSPHRASE", "team-pass")


def test_no_config_errors_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["data", "list"])
    assert result.exit_code == 1
    assert "no data: config" in result.output


def test_missing_env_var_names_it(tmp_path, monkeypatch):
    _project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EZPZ_DATA_ACCESS_KEY", raising=False)
    result = runner.invoke(app, ["data", "list"])
    assert result.exit_code == 1
    assert "EZPZ_DATA_ACCESS_KEY" in result.output


@pytest.mark.skipif(not RCLONE, reason="rclone not installed")
def test_push_list_pull_round_trip(tmp_path, monkeypatch):
    from ezpz.datastore.rclone import local_backend
    import ezpz.cli.main as cli

    bucket = str(tmp_path / "bucket")
    monkeypatch.setattr(cli, "_backend_from_config", lambda cfg, secrets: local_backend(bucket))

    alice = _project(tmp_path / "alice")
    _set_env(monkeypatch)
    monkeypatch.chdir(alice)
    r1 = runner.invoke(app, ["data", "push", "invoices_v1@1"])
    assert r1.exit_code == 0, r1.output
    assert "pushed" in r1.output

    r2 = runner.invoke(app, ["data", "list"])
    assert r2.exit_code == 0
    assert "invoices_v1" in r2.output and "1" in r2.output

    # second push of same version is refused
    r3 = runner.invoke(app, ["data", "push", "invoices_v1@1"])
    assert r3.exit_code == 1
    assert "bump the version" in r3.output

    # bob pulls into an empty project (same bucket, same passphrase)
    bob = tmp_path / "bob"
    (bob / "datasets").mkdir(parents=True)
    (bob / "ezpz.yaml").write_text('data:\n  endpoint: "http://unused.local"\n  bucket: "unused"\n')
    monkeypatch.chdir(bob)
    r4 = runner.invoke(app, ["data", "pull", "invoices_v1@1"])
    assert r4.exit_code == 0, r4.output
    assert (bob / "datasets" / "invoices_v1" / "docs" / "inv-001.txt").read_text() == "inv-001 total 42"
