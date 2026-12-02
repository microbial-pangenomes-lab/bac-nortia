"""default.yaml agrees with the dataclass, and unknown config keys are reported."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest
import yaml

import bac_nortia
from bac_nortia.config import NortiaConfig, load_config

DEFAULT_YAML = Path(bac_nortia.__file__).parents[2] / "config" / "default.yaml"


def test_dataclass_defaults_match_default_yaml():
    """Installed packages lack default.yaml, so it must match the dataclass defaults."""
    if not DEFAULT_YAML.exists():
        pytest.skip("not a source checkout")
    yml = yaml.safe_load(DEFAULT_YAML.read_text())
    dc = dataclasses.asdict(NortiaConfig())
    differ = {k: (dc[k], v) for k, v in yml.items()
              if k in dc and dc[k] != v and not (dc[k] is None and v == {})}
    assert not differ, differ


def test_default_yaml_has_no_unknown_keys():
    if not DEFAULT_YAML.exists():
        pytest.skip("not a source checkout")
    fields = {f.name for f in dataclasses.fields(NortiaConfig)}
    assert set(yaml.safe_load(DEFAULT_YAML.read_text())) <= fields


def test_default_seed_is_none():
    """No seed unless asked for, as documented."""
    assert load_config().random_seed is None
    assert NortiaConfig().random_seed is None


def test_removed_key_is_reported(tmp_path, caplog):
    """use_gpu_correlation (removed in 0.2.0) changes behaviour silently, so it is reported."""
    cfg = tmp_path / "old.yaml"
    cfg.write_text("use_gpu_correlation: false\n")
    caplog.set_level(logging.WARNING, logger="bac_nortia")
    load_config(str(cfg))
    assert "use_gpu_correlation" in caplog.text
    assert "removed in 0.2.0" in caplog.text


def test_misspelt_key_is_reported_and_ignored(tmp_path, caplog):
    cfg = tmp_path / "typo.yaml"
    cfg.write_text("min_af: 0.05\ncorelation_threshold: 0.5\n")
    caplog.set_level(logging.WARNING, logger="bac_nortia")
    config = load_config(str(cfg))
    assert "corelation_threshold" in caplog.text
    assert config.min_af == 0.05
    assert config.correlation_threshold == NortiaConfig().correlation_threshold


def test_known_keys_and_cli_overrides_do_not_warn(tmp_path, caplog):
    cfg = tmp_path / "ok.yaml"
    cfg.write_text("min_af: 0.05\nvariant_inputs: [[rtab, x.Rtab]]\n")
    caplog.set_level(logging.WARNING, logger="bac_nortia")
    load_config(str(cfg), cli_overrides={"random_seed": 3, "model": "lightgbm"})
    load_config(cli_overrides={"random_seed": 3})
    assert caplog.text == ""
