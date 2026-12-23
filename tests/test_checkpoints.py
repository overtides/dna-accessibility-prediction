# test_checkpoints.py
# Tests for the standard checkpoint format, saving, discovery, and loading.

import json

import pytest
import torch
import torch.nn as nn

import modeling.checkpoints as checkpoints
import modeling.train as train_module
from modeling.checkpoints import (
    CHECKPOINT_FORMAT_VERSION,
    build_model_from_checkpoint,
    find_checkpoint,
    get_checkpoint_dir,
    load_checkpoint,
    restore_training_state,
    save_checkpoint,
    update_manifest,
)
from modeling.model import Net
from torch.utils.data import DataLoader, TensorDataset


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(train_module, "RUNS_DIR", tmp_path / "runs")
    return tmp_path / "runs"


def make_net(seq_len=64, kernel_size=5):
    return Net(seq_len=seq_len, kernel_size=kernel_size)


def test_save_checkpoint_stores_weights_and_metadata(tmp_path):
    model = make_net()
    optimizer = torch.optim.Adam(model.parameters())

    path = save_checkpoint(
        tmp_path / "best.pth", model, epoch=3, metrics={"test_acc": 0.9},
        optimizer=optimizer, exp_name="Experiment_1",
    )

    data = torch.load(path, weights_only=True)
    assert data["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert data["epoch"] == 3
    assert data["exp_name"] == "Experiment_1"
    assert data["metrics"] == {"test_acc": 0.9}
    assert data["model_config"] == {"seq_len": 64, "kernel_size": 5}
    assert "optimizer_state_dict" in data
    assert not path.with_name("best.pth.tmp").exists()


def test_save_checkpoint_without_optimizer_omits_optimizer_state(tmp_path):
    path = save_checkpoint(tmp_path / "x.pth", make_net(), epoch=1)

    assert "optimizer_state_dict" not in torch.load(path, weights_only=True)


def test_load_checkpoint_round_trips_weights(tmp_path):
    model = make_net()
    path = save_checkpoint(tmp_path / "x.pth", model, epoch=2)

    loaded = load_checkpoint(path)

    assert loaded["legacy"] is False
    assert loaded["epoch"] == 2
    for key, value in model.state_dict().items():
        assert torch.equal(loaded["model_state_dict"][key], value)


def test_load_checkpoint_wraps_legacy_state_dict(tmp_path):
    model = make_net()
    path = tmp_path / "best_epoch2.pth"
    torch.save(model.state_dict(), path)

    loaded = load_checkpoint(path)

    assert loaded["legacy"] is True
    assert loaded["model_config"] == {}
    assert set(loaded["model_state_dict"]) == set(model.state_dict())


def test_load_checkpoint_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_checkpoint(tmp_path / "missing.pth")


def test_load_checkpoint_rejects_non_dictionary(tmp_path):
    path = tmp_path / "bad.pth"
    torch.save(torch.zeros(2), path)

    with pytest.raises(ValueError, match="Unrecognized checkpoint"):
        load_checkpoint(path)


def test_load_checkpoint_rejects_newer_format(tmp_path):
    path = tmp_path / "future.pth"
    torch.save({"format_version": 99, "model_state_dict": {}}, path)

    with pytest.raises(ValueError, match="checkpoint format 99"):
        load_checkpoint(path)


def test_build_model_from_checkpoint_recreates_model(tmp_path):
    model = make_net(seq_len=80, kernel_size=7)
    path = save_checkpoint(tmp_path / "x.pth", model, epoch=1)

    rebuilt = build_model_from_checkpoint(load_checkpoint(path))

    assert (rebuilt.seq_len, rebuilt.kernel_size) == (80, 7)
    assert not rebuilt.training
    x = torch.rand(2, 4, 80)
    assert torch.allclose(rebuilt(x), model.eval()(x))


def test_build_model_from_legacy_checkpoint_needs_settings(tmp_path):
    path = tmp_path / "legacy.pth"
    torch.save(make_net().state_dict(), path)
    checkpoint = load_checkpoint(path)

    with pytest.raises(ValueError, match="pass them explicitly"):
        build_model_from_checkpoint(checkpoint)

    model = build_model_from_checkpoint(checkpoint, seq_len=64, kernel_size=5)
    assert model.seq_len == 64


def test_restore_training_state_returns_completed_epochs(tmp_path):
    model = make_net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model(torch.rand(1, 4, 64)).sum().backward()
    optimizer.step()
    path = save_checkpoint(tmp_path / "last.pth", model, epoch=4, optimizer=optimizer)

    new_model = make_net()
    new_optimizer = torch.optim.Adam(new_model.parameters(), lr=0.01)
    epochs_done = restore_training_state(load_checkpoint(path), new_model, new_optimizer)

    assert epochs_done == 4
    assert len(new_optimizer.state_dict()["state"]) > 0
    assert torch.equal(new_model.conv1.weight, model.conv1.weight)


def test_restore_training_state_requires_optimizer_state(tmp_path):
    path = save_checkpoint(tmp_path / "best.pth", make_net(), epoch=1)
    model = make_net()

    with pytest.raises(ValueError, match="no optimizer state"):
        restore_training_state(load_checkpoint(path), model, torch.optim.Adam(model.parameters()))


def test_update_manifest_tracks_best_and_last(tmp_path):
    update_manifest(tmp_path, "best", tmp_path / "best.pth", 2, {"test_acc": 0.8})
    update_manifest(tmp_path, "last", tmp_path / "last.pth", 5, {"test_acc": 0.7})

    manifest = json.loads((tmp_path / "manifest.json").read_text())

    assert manifest["best"] == {"file": "best.pth", "epoch": 2, "metrics": {"test_acc": 0.8}}
    assert manifest["last"]["epoch"] == 5


def test_update_manifest_recovers_from_corrupt_file(tmp_path):
    (tmp_path / "manifest.json").write_text("{not json")

    update_manifest(tmp_path, "best", tmp_path / "best.pth", 1, {})

    assert json.loads((tmp_path / "manifest.json").read_text())["best"]["epoch"] == 1


def test_find_checkpoint_by_experiment_name(runs_dir):
    ckpt_dir = get_checkpoint_dir("Experiment_1")
    save_checkpoint(ckpt_dir / "best.pth", make_net(), 1)
    save_checkpoint(ckpt_dir / "last.pth", make_net(), 2)

    assert find_checkpoint("Experiment_1").name == "best.pth"
    assert find_checkpoint("Experiment_1", "last").name == "last.pth"


def test_find_checkpoint_accepts_file_and_directories(runs_dir):
    ckpt_dir = get_checkpoint_dir("Experiment_1")
    best = save_checkpoint(ckpt_dir / "best.pth", make_net(), 1)

    assert find_checkpoint(best) == best
    assert find_checkpoint(ckpt_dir) == best
    assert find_checkpoint(ckpt_dir.parent) == best


def test_find_checkpoint_falls_back_to_latest_legacy_file(runs_dir):
    ckpt_dir = get_checkpoint_dir("Old")
    ckpt_dir.mkdir(parents=True)
    for epoch in (1, 3, 2):
        torch.save(make_net().state_dict(), ckpt_dir / f"best_epoch{epoch}.pth")

    assert find_checkpoint("Old").name == "best_epoch3.pth"

    with pytest.raises(FileNotFoundError):
        find_checkpoint("Old", "last")


def test_find_checkpoint_errors(runs_dir):
    with pytest.raises(FileNotFoundError, match="No 'best' checkpoint"):
        find_checkpoint("Nope")

    with pytest.raises(ValueError, match="kind must be"):
        find_checkpoint("Nope", "middle")


# - - - - - Train integration - - - - -

def make_trainer(exp_name="Exp"):
    inputs = torch.rand(8, 4, 64)
    labels = torch.tensor([0.0, 1.0] * 4)
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=4)
    model = make_net()

    return train_module.Train(
        model=model, train_loader=loader, val_loader=None,
        optimizer=torch.optim.Adam(model.parameters()), num_epochs=3,
        device=torch.device("cpu"), exp_name=exp_name,
    )


def test_trainer_saves_best_and_last(runs_dir):
    trainer = make_trainer()

    trainer.save_best_model(0.6, 0, metrics={"val_acc": 0.5})
    trainer.save_best_model(0.8, 1)
    trainer.save_best_model(0.7, 2)
    trainer.writer.close()

    ckpt_dir = runs_dir / "Exp" / "checkpoints"
    best = load_checkpoint(ckpt_dir / "best.pth")
    last = load_checkpoint(ckpt_dir / "last.pth")

    assert best["epoch"] == 2 and best["metrics"]["test_acc"] == 0.8
    assert last["epoch"] == 3 and "optimizer_state_dict" in last
    assert trainer.best_model == ckpt_dir / "best.pth"
    assert sorted(p.name for p in ckpt_dir.iterdir()) == ["best.pth", "last.pth", "manifest.json"]

    manifest = json.loads((ckpt_dir / "manifest.json").read_text())
    assert manifest["best"]["epoch"] == 2
    assert manifest["last"]["epoch"] == 3


def test_trainer_saves_best_even_when_accuracy_is_zero(runs_dir):
    trainer = make_trainer()

    trainer.save_best_model(0.0, 0)
    trainer.writer.close()

    assert (runs_dir / "Exp" / "checkpoints" / "best.pth").is_file()


def test_trainer_supports_nested_experiment_names(runs_dir):
    trainer = make_trainer("grid_search/lr_0.001_bs_32_ks_5")

    trainer.save_best_model(0.9, 0)
    trainer.writer.close()

    assert find_checkpoint("grid_search/lr_0.001_bs_32_ks_5").is_file()