"""Configuration manager: merging, saving, environment overrides and file permissions."""

import os
import stat

import pytest
import yaml

from matsimpy.config import ConfigManager, get_config


def _saved(config_dir):
    return yaml.safe_load((config_dir / "config.yaml").read_text())


def _device(config_dir):
    return _saved(config_dir)["calculator"]["mattersim"]["default_device"]


def test_set_and_get(tmp_path):
    config = ConfigManager(config_dir=tmp_path / ".matsimpy")
    config.set("calculator.mattersim.default_device", "cuda")
    assert config.get("calculator.mattersim.default_device") == "cuda"
    assert _device(tmp_path / ".matsimpy") == "cpu"  # only the file default is saved


def test_set_with_save_persists_the_value(tmp_path):
    config_dir = tmp_path / ".matsimpy"
    ConfigManager(config_dir=config_dir).set("io.precision", 7, save=True)
    assert ConfigManager(config_dir=config_dir, auto_create=False).get("io.precision") == 7
    assert _saved(config_dir)["io"]["precision"] == 7


def test_paths_are_expanded(tmp_path):
    config = ConfigManager(config_dir=tmp_path / ".matsimpy")
    model_path = config.get("paths.models")
    assert isinstance(model_path, str) and "~" not in model_path


def test_config_file_and_directory(tmp_path):
    config = ConfigManager(config_dir=tmp_path / ".matsimpy")
    assert config.get_config_file() == tmp_path / ".matsimpy" / "config.yaml"
    assert config.get_config_dir() == tmp_path / ".matsimpy"


@pytest.mark.parametrize("variable, text, key, expected", [
    ("MATSIMPY_CALCULATOR__DFT__DEFAULT_RESTART", "false", "calculator.dft.default_restart", False),
    ("MATSIMPY_PERFORMANCE__CACHE_SIZE_MB", "200", "performance.cache_size_mb", 200),
])
def test_environment_override_parses_the_type(monkeypatch, tmp_path, variable, text, key, expected):
    monkeypatch.setenv(variable, text)
    value = ConfigManager(config_dir=tmp_path / ".matsimpy", auto_create=False).get(key)
    assert value == expected and isinstance(value, type(expected))


def test_get_config_reads_defaults_and_the_given_default():
    assert get_config("calculator.mattersim.default_device") == "cpu"
    assert get_config("nonexistent.key", default="test_default") == "test_default"


def test_environment_values_are_not_persisted(monkeypatch, tmp_path):
    """0.8.2 regression: a MATSIMPY_* value must never reach config.yaml."""
    config_dir = tmp_path / ".matsimpy"
    monkeypatch.setenv("MATSIMPY_CALCULATOR__MATTERSIM__DEFAULT_DEVICE", "cuda")
    config = ConfigManager(config_dir=config_dir)  # auto-creates the file
    assert config.get("calculator.mattersim.default_device") == "cuda"
    assert _device(config_dir) == "cpu"
    config.set("performance.cache_size_mb", 7, save=True)
    assert _device(config_dir) == "cpu"
    monkeypatch.delenv("MATSIMPY_CALCULATOR__MATTERSIM__DEFAULT_DEVICE")
    assert ConfigManager(config_dir=config_dir).get("performance.cache_size_mb") == 7


def test_reset_saves_the_defaults_and_keeps_the_environment_override(monkeypatch, tmp_path):
    config_dir = tmp_path / ".matsimpy"
    monkeypatch.setenv("MATSIMPY_CALCULATOR__MATTERSIM__DEFAULT_DEVICE", "cuda")
    config = ConfigManager(config_dir=config_dir)
    config.set("calculator.mattersim.default_device", "mps")
    config.reset()
    assert _device(config_dir) == "cpu"
    assert config.get("calculator.mattersim.default_device") == "cuda"


def test_the_created_config_file_is_owner_only(tmp_path):
    config_dir = tmp_path / ".matsimpy"
    ConfigManager(config_dir=config_dir)  # the API key of the agent lives here
    assert stat.S_IMODE((config_dir / "config.yaml").stat().st_mode) == 0o600


def test_an_older_config_file_gains_the_settings_added_later(tmp_path):
    """0.12 has no ai.provider: loading such a file writes the new section out."""
    config_dir = tmp_path / ".matsimpy"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text("calculator:\n  mattersim:\n    default_device: cuda\n")
    ConfigManager(config_dir=config_dir)
    saved = _saved(config_dir)
    assert saved["calculator"]["mattersim"]["default_device"] == "cuda"
    assert saved["ai"]["provider"] == {"api_key": None, "model": "deepseek-flash",
                                       "base_url": "https://api.deepseek.com",
                                       "reasoning_effort": "high"}


def test_a_complete_config_file_is_left_alone(tmp_path):
    """Only the keys a newer version added cause a write; comments survive otherwise."""
    config_dir = tmp_path / ".matsimpy"
    ConfigManager(config_dir=config_dir)
    commented = "# keep me\n" + (config_dir / "config.yaml").read_text()
    (config_dir / "config.yaml").write_text(commented)
    ConfigManager(config_dir=config_dir)
    assert (config_dir / "config.yaml").read_text() == commented


def test_a_broken_config_file_is_not_rewritten(tmp_path):
    config_dir = tmp_path / ".matsimpy"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text("the: [unclosed\n")
    with pytest.warns(UserWarning, match="Failed to load config file"):
        config = ConfigManager(config_dir=config_dir)
    assert config.get("calculator.mattersim.default_device") == "cpu"
    assert (config_dir / "config.yaml").read_text() == "the: [unclosed\n"


def test_save_tightens_a_world_readable_config_file(tmp_path):
    config_dir = tmp_path / ".matsimpy"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text("{}\n")
    os.chmod(config_dir / "config.yaml", 0o644)
    ConfigManager(config_dir=config_dir).set("logging.level", "DEBUG", save=True)
    assert stat.S_IMODE((config_dir / "config.yaml").stat().st_mode) == 0o600
    assert _saved(config_dir)["logging"]["level"] == "DEBUG"


def test_home_is_redirected_for_tests():
    assert "matsimpy-test-home-" in os.path.expanduser("~")
