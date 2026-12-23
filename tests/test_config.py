# test_config.py
# Tests for configuration defaults, loading, validation, saving, and run records.

import json
import subprocess
from dataclasses import asdict
from datetime import datetime

import pytest

import config
from config import (
    Config,
    PreprocessingConfig,
    SplitConfig,
    ModelConfig,
    FrozenBackboneConfig,
    config_from_dict,
    load_config,
    save_config,
    save_run_record,
)


# -------------------- default configuration --------------------

def test_default_config_values():
    cfg = Config()

    assert cfg.seed is None
    assert cfg.num_workers == 4
    assert len(cfg.beds) == 4
    assert len(cfg.cross_tissue_beds) == 2
    assert len(cfg.experiments) == 5
    assert cfg.preprocessing == PreprocessingConfig()
    assert cfg.split == SplitConfig()
    assert cfg.frozen == FrozenBackboneConfig()


def test_default_experiments_have_expected_settings():
    cfg = Config()

    assert cfg.experiments[0].kernel_size == 5
    assert cfg.experiments[1].kernel_size == 11
    assert cfg.experiments[2].learning_rate == 0.01
    assert cfg.experiments[3].batch_size == 16


def test_default_lists_are_independent():
    cfg1 = Config()
    cfg2 = Config()

    cfg1.beds.append("extra.bed")

    assert "extra.bed" not in cfg2.beds


# -------------------- configuration validation --------------------

def test_valid_default_config_passes_validation():
    Config().validate()


def test_config_accepts_valid_custom_settings():
    cfg = Config(seed=42, num_workers=0)
    cfg.validate()

    assert cfg.seed == 42
    assert cfg.num_workers == 0


@pytest.mark.parametrize("cross_tissue_beds", [
    [],
    ["one.bed"],
    ["one.bed", "two.bed", "three.bed"],
])
def test_validation_rejects_invalid_cross_tissue_beds(cross_tissue_beds):
    cfg = Config(cross_tissue_beds=cross_tissue_beds)

    with pytest.raises(ValueError, match="cross_tissue_beds"):
        cfg.validate()


def test_validation_rejects_wrong_number_of_experiments():
    cfg = Config(experiments=[])

    with pytest.raises(ValueError, match="Expected"):
        cfg.validate()


@pytest.mark.parametrize("train, val", [
    (0, 0.15),
    (-0.1, 0.15),
    (0.7, 0),
    (0.7, -0.1),
    (0.7, 0.3),
    (0.6, 0.4),
    (1.0, 0.0),
])
def test_validation_rejects_invalid_split(train, val):
    cfg = Config(split=SplitConfig(train=train, val=val))

    with pytest.raises(ValueError, match="split.train"):
        cfg.validate()


@pytest.mark.parametrize("field, value", [
    ("kernel_size", 0),
    ("batch_size", 0),
    ("epochs", 0),
    ("learning_rate", 0),
    ("learning_rate", -0.1),
])
def test_validation_rejects_invalid_experiment_settings(field, value):
    experiments = Config().experiments
    setattr(experiments[0], field, value)

    cfg = Config(experiments=experiments)

    with pytest.raises(ValueError, match="Invalid model settings"):
        cfg.validate()


def test_validation_rejects_invalid_frozen_settings():
    frozen = FrozenBackboneConfig(kernel_size=0)
    cfg = Config(frozen=frozen)

    with pytest.raises(ValueError, match="Invalid model settings"):
        cfg.validate()


def test_validation_rejects_negative_num_workers():
    cfg = Config(num_workers=-1)

    with pytest.raises(ValueError, match="num_workers"):
        cfg.validate()


# -------------------- configuration dictionary loading --------------------

def test_config_from_dict_loads_nested_settings():
    data = {
        "seed": 123,
        "num_workers": 2,
        "preprocessing": {
            "max_positives": 100
        },
        "split": {
            "train": 0.8,
            "val": 0.1
        },
        "frozen": {
            "kernel_size": 7
        }
    }

    cfg = config_from_dict(data)

    assert cfg.seed == 123
    assert cfg.num_workers == 2
    assert cfg.preprocessing.max_positives == 100
    assert cfg.split.train == 0.8
    assert cfg.split.val == 0.1
    assert cfg.frozen.kernel_size == 7


def test_config_from_dict_loads_experiment_settings():
    experiments = [
        {
            "kernel_size": 3,
            "learning_rate": 0.005,
            "batch_size": 32,
            "epochs": 10,
        }
        for _ in range(5)
    ]

    cfg = config_from_dict({"experiments": experiments})

    assert len(cfg.experiments) == 5
    assert cfg.experiments[0].kernel_size == 3
    assert cfg.experiments[0].learning_rate == 0.005
    assert cfg.experiments[0].batch_size == 32
    assert cfg.experiments[0].epochs == 10


def test_config_from_dict_rejects_unknown_top_level_key():
    with pytest.raises(ValueError, match="Unknown key"):
        config_from_dict({"unknown_setting": True})


def test_config_from_dict_rejects_unknown_nested_key():
    with pytest.raises(ValueError, match="preprocessing"):
        config_from_dict({
            "preprocessing": {
                "unknown_setting": True
            }
        })


def test_config_from_dict_rejects_unknown_experiment_key():
    experiments = [
        {"unknown_setting": True}
        for _ in range(5)
    ]

    with pytest.raises(ValueError, match="experiments"):
        config_from_dict({"experiments": experiments})


def test_config_from_dict_does_not_modify_input():
    data = {"seed": 42}

    config_from_dict(data)

    assert data == {"seed": 42}


# -------------------- configuration file loading --------------------

def test_load_config_without_path_returns_defaults():
    cfg = load_config()

    assert isinstance(cfg, Config)
    assert cfg.num_workers == 4


def test_load_config_reads_json_file(tmp_path):
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({
        "seed": 42,
        "num_workers": 2
    }))

    cfg = load_config(config_file)

    assert cfg.seed == 42
    assert cfg.num_workers == 2


def test_load_config_raises_for_missing_file(tmp_path):
    missing_file = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config(missing_file)


# -------------------- configuration saving --------------------

def test_save_config_writes_json_file(tmp_path):
    cfg = Config(seed=42)
    output_file = tmp_path / "saved" / "config.json"

    result = save_config(cfg, output_file)

    assert result == output_file
    assert output_file.exists()

    with output_file.open() as f:
        saved_data = json.load(f)

    assert saved_data == asdict(cfg)


def test_save_config_creates_parent_directories(tmp_path):
    cfg = Config()
    output_file = tmp_path / "nested" / "folder" / "config.json"

    save_config(cfg, output_file)

    assert output_file.exists()


# -------------------- Git commit information --------------------

def test_git_commit_returns_hash(monkeypatch):
    def mock_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout="abc123\n",
            stderr=""
        )

    monkeypatch.setattr(config.subprocess, "run", mock_run)

    assert config._git_commit() == "abc123"


def test_git_commit_returns_none_when_git_fails(monkeypatch):
    def mock_run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(config.subprocess, "run", mock_run)

    assert config._git_commit() is None


def test_git_commit_returns_none_on_os_error(monkeypatch):
    def mock_run(*args, **kwargs):
        raise OSError("Git unavailable")

    monkeypatch.setattr(config.subprocess, "run", mock_run)

    assert config._git_commit() is None


# -------------------- run record saving --------------------

def test_save_run_record_saves_best_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_git_commit", lambda: "abc123")

    cfg = Config(seed=42)
    history = [
        {"epoch": 1, "val_acc": 0.75},
        {"epoch": 2, "val_acc": 0.90},
        {"epoch": 3, "val_acc": 0.85},
    ]

    output_file = tmp_path / "run.json"

    result = save_run_record(
        output_file,
        cfg,
        exp_id=1,
        exp_name="TestExperiment",
        history=history
    )

    assert result == output_file

    with output_file.open() as f:
        record = json.load(f)

    assert record["experiment"] == 1
    assert record["name"] == "TestExperiment"
    assert record["git_commit"] == "abc123"
    assert record["best_epoch"] == history[1]
    assert record["history"] == history
    assert record["config"] == asdict(cfg)
    assert record["settings"] == {}

    datetime.fromisoformat(record["timestamp"])


def test_save_run_record_handles_empty_history(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_git_commit", lambda: None)

    output_file = tmp_path / "empty_run.json"

    save_run_record(
        output_file,
        Config(),
        exp_id=2,
        exp_name="EmptyExperiment",
        history=[]
    )

    with output_file.open() as f:
        record = json.load(f)

    assert record["best_epoch"] is None
    assert record["history"] == []
    assert record["git_commit"] is None


def test_save_run_record_uses_first_epoch_when_accuracies_tie(
    tmp_path,
    monkeypatch
):
    monkeypatch.setattr(config, "_git_commit", lambda: None)

    history = [
        {"epoch": 1, "val_acc": 0.9},
        {"epoch": 2, "val_acc": 0.9},
    ]

    output_file = tmp_path / "tie_run.json"

    save_run_record(
        output_file,
        Config(),
        exp_id=1,
        exp_name="TieExperiment",
        history=history
    )

    with output_file.open() as f:
        record = json.load(f)

    assert record["best_epoch"] == history[0]


def test_save_run_record_saves_extra_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_git_commit", lambda: "test-commit")

    output_file = tmp_path / "settings_run.json"
    extra = {"dataset": "test", "fold": 2}

    save_run_record(
        output_file,
        Config(),
        exp_id=3,
        exp_name="SettingsExperiment",
        history=[],
        extra=extra
    )

    with output_file.open() as f:
        record = json.load(f)

    assert record["settings"] == extra