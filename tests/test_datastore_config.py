"""DataConfig reads the `data:` section of ezpz.yaml; secrets resolve by env-var NAME."""
import pytest

from ezpz.datastore.config import (
    DataConfig,
    MissingEnvVar,
    load_data_config,
    resolve_secrets,
)


def _write_yaml(root, body: str):
    (root / "ezpz.yaml").write_text(body)


def test_load_returns_none_when_no_file(tmp_path):
    assert load_data_config(str(tmp_path)) is None


def test_load_returns_none_when_no_data_section(tmp_path):
    _write_yaml(tmp_path, "other:\n  x: 1\n")
    assert load_data_config(str(tmp_path)) is None


def test_load_parses_data_section_with_defaults(tmp_path):
    _write_yaml(
        tmp_path,
        "data:\n"
        '  endpoint: "https://acct.r2.cloudflarestorage.com"\n'
        '  bucket: "ezpz-datasets"\n',
    )
    cfg = load_data_config(str(tmp_path))
    assert cfg is not None
    assert cfg.endpoint == "https://acct.r2.cloudflarestorage.com"
    assert cfg.bucket == "ezpz-datasets"
    assert cfg.region == "auto"                       # default applied
    assert cfg.passphrase_env == "EZPZ_DATA_PASSPHRASE"  # default env-var name


def test_resolve_secrets_reads_named_env_vars(tmp_path):
    cfg = DataConfig(endpoint="e", bucket="b")
    env = {
        "EZPZ_DATA_ACCESS_KEY": "AK",
        "EZPZ_DATA_SECRET_KEY": "SK",
        "EZPZ_DATA_PASSPHRASE": "hunter2",
    }
    secrets = resolve_secrets(cfg, env)
    assert (secrets.access_key, secrets.secret_key, secrets.passphrase) == ("AK", "SK", "hunter2")


def test_resolve_secrets_raises_named_error_when_missing(tmp_path):
    cfg = DataConfig(endpoint="e", bucket="b")
    with pytest.raises(MissingEnvVar) as exc:
        resolve_secrets(cfg, {"EZPZ_DATA_ACCESS_KEY": "AK"})  # secret + passphrase missing
    assert exc.value.var == "EZPZ_DATA_SECRET_KEY"            # names the first missing var
