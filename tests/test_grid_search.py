
# Tests for grid-search dataset splitting, hyperparameter combinations, and training workflow.

from pathlib import Path
from unittest.mock import Mock

import torch
from torch.utils.data import Subset

import grid_search


def make_dataset():
    class FakeDataset:
        def __init__(self, *args, **kwargs):
            self.pos_file = kwargs["pos_file"]
            self.neg_file = kwargs["neg_file"]

        def __len__(self):
            return 100

    return FakeDataset


def make_chromosomes():
    # 70 training samples, 16 validation samples, 14 test samples.
    return (
        ["chr1"] * 35 + ["chr11"] * 8 + ["chr8"] * 7,
        ["chr2"] * 35 + ["chr12"] * 8 + ["chr9"] * 7,
    )


def make_trainer(exp_dir):
    trainer = Mock()
    trainer.num_epochs = 5
    trainer.exp_dir = Path(exp_dir)
    trainer.best_acc = 0.85

    trainer.train_epoch.return_value = (0.5, 0.8)
    trainer.val_epoch.return_value = (0.4, 0.85)
    trainer.test_model.return_value = (0.3, 0.9)

    # Prevent early stopping so all five epochs execute.
    trainer.early_stopping.return_value = False

    trainer.model = Mock()
    trainer.writer = Mock()

    return trainer


def setup_grid_search(monkeypatch, tmp_path, train_factory=None):
    pos_chroms, neg_chroms = make_chromosomes()

    monkeypatch.setattr(
        grid_search.SequenceProcessor,
        "calculate_length",
        lambda self, files: 100,
    )

    monkeypatch.setattr(
        grid_search,
        "SequenceDataset",
        make_dataset(),
    )

    monkeypatch.setattr(
        grid_search,
        "get_chromosomes",
        lambda path: pos_chroms if "pos" in str(path) else neg_chroms,
    )

    monkeypatch.setattr(
        grid_search,
        "DataLoader",
        lambda *args, **kwargs: Mock(),
    )

    monkeypatch.setattr(
        grid_search,
        "Net",
        lambda **kwargs: Mock(parameters=Mock(return_value=[])),
    )

    monkeypatch.setattr(
        grid_search.torch.optim,
        "Adam",
        lambda *args, **kwargs: Mock(),
    )

    if train_factory is None:
        train_factory = lambda **kwargs: make_trainer(
            tmp_path / kwargs["exp_name"]
        )

    monkeypatch.setattr(
        grid_search,
        "Train",
        train_factory,
    )


def test_grid_search_resolves_input_paths(monkeypatch, tmp_path):
    resolved = []

    monkeypatch.setattr(
        grid_search,
        "resolve_path",
        lambda path: resolved.append(path) or f"/resolved/{path}",
    )

    setup_grid_search(monkeypatch, tmp_path)

    grid_search.grid_search("positive.fa", "negative.fa")

    assert resolved == ["positive.fa", "negative.fa"]


def test_grid_search_runs_all_twelve_combinations(monkeypatch, tmp_path):
    model_calls = []
    optimizer_calls = []
    loader_calls = []
    trainer_calls = []

    def fake_model(**kwargs):
        model_calls.append(kwargs)
        return Mock(parameters=Mock(return_value=[]))

    def fake_optimizer(params, lr):
        optimizer_calls.append(lr)
        return Mock()

    def fake_loader(dataset, **kwargs):
        loader_calls.append(kwargs)
        return Mock()

    def fake_train(**kwargs):
        trainer_calls.append(kwargs)
        return make_trainer(tmp_path / kwargs["exp_name"])

    setup_grid_search(monkeypatch, tmp_path, fake_train)

    monkeypatch.setattr(grid_search, "DataLoader", fake_loader)
    monkeypatch.setattr(grid_search, "Net", fake_model)
    monkeypatch.setattr(
        grid_search.torch.optim,
        "Adam",
        fake_optimizer,
    )

    grid_search.grid_search()

    assert len(model_calls) == 12
    assert len(optimizer_calls) == 12
    assert len(trainer_calls) == 12

    # 3 loaders per configuration plus 1 final evaluation loader.
    assert len(loader_calls) == 37

    actual_kernels = {kwargs["kernel_size"] for kwargs in model_calls}
    actual_learning_rates = set(optimizer_calls)
    actual_batch_sizes = {kwargs["batch_size"] for kwargs in loader_calls}

    assert actual_kernels == {3, 5, 7}
    assert actual_learning_rates == {0.001, 0.003}
    assert actual_batch_sizes == {32, 64}


def test_grid_search_uses_expected_dataset_split(monkeypatch, tmp_path):
    loader_datasets = []

    def fake_loader(dataset, **kwargs):
        loader_datasets.append(dataset)
        return Mock()

    setup_grid_search(monkeypatch, tmp_path)
    monkeypatch.setattr(grid_search, "DataLoader", fake_loader)

    grid_search.grid_search()

    # The first three loaders correspond to train, validation, and test.
    train_dataset, validation_dataset, test_dataset = loader_datasets[:3]

    assert isinstance(train_dataset, Subset)
    assert isinstance(validation_dataset, Subset)
    assert isinstance(test_dataset, Subset)

    assert len(train_dataset) == 70
    assert len(validation_dataset) == 16
    assert len(test_dataset) == 14


def test_grid_search_runs_five_epochs_per_combination(monkeypatch, tmp_path):
    trainers = []

    def fake_train(**kwargs):
        trainer = make_trainer(tmp_path / kwargs["exp_name"])
        trainers.append(trainer)
        return trainer

    setup_grid_search(monkeypatch, tmp_path, fake_train)

    grid_search.grid_search()

    assert len(trainers) == 12

    for trainer in trainers:
        assert trainer.train_epoch.call_count == 5
        assert trainer.val_epoch.call_count == 5
        assert trainer.save_best_model.call_count == 5
        trainer.early_stopping.assert_called_with(0.4)

    # The best trainer gets an additional confusion-matrix evaluation.
    confusion_calls = [
        trainer.plot_best_confusion_matrix.call_count
        for trainer in trainers
    ]

    assert confusion_calls.count(2) == 1
    assert confusion_calls.count(1) == 11


def test_grid_search_logs_metrics_and_closes_writer(monkeypatch, tmp_path):
    trainers = []

    def fake_train(**kwargs):
        trainer = make_trainer(tmp_path / kwargs["exp_name"])
        trainers.append(trainer)
        return trainer

    setup_grid_search(monkeypatch, tmp_path, fake_train)

    grid_search.grid_search()

    assert len(trainers) == 12

    for trainer in trainers:
        trainer.writer.add_graph.assert_called_once()

    # Non-winning trainers are closed during the search.
    # The winning trainer is closed after final evaluation.
    for trainer in trainers:
        trainer.writer.close.assert_called_once()

    # add_hparams is not called by the current grid_search.py implementation.
    for trainer in trainers:
        trainer.writer.add_hparams.assert_not_called()


def test_grid_search_creates_cpu_models_and_loaders(monkeypatch, tmp_path):
    model_calls = []
    loader_calls = []
    train_calls = []

    def fake_model(**kwargs):
        model_calls.append(kwargs)
        return Mock(parameters=Mock(return_value=[]))

    def fake_loader(dataset, **kwargs):
        loader_calls.append((dataset, kwargs))
        return Mock()

    def fake_train(**kwargs):
        train_calls.append(kwargs)
        return make_trainer(tmp_path / kwargs["exp_name"])

    setup_grid_search(monkeypatch, tmp_path, fake_train)

    monkeypatch.setattr(grid_search, "DataLoader", fake_loader)
    monkeypatch.setattr(grid_search, "Net", fake_model)
    monkeypatch.setattr(
        grid_search.torch.optim,
        "Adam",
        lambda *args, **kwargs: Mock(),
    )

    grid_search.grid_search()

    assert len(model_calls) == 12
    assert len(loader_calls) == 37
    assert len(train_calls) == 12

    for model_kwargs in model_calls:
        assert model_kwargs["seq_len"] == 100
        assert model_kwargs["kernel_size"] in [3, 5, 7]

    for _, loader_kwargs in loader_calls:
        assert loader_kwargs["num_workers"] == 4
        assert loader_kwargs["batch_size"] in [32, 64]

    for train_kwargs in train_calls:
        assert train_kwargs["device"] == torch.device("mps") or (
            train_kwargs["device"] == torch.device("cpu")
        )
        assert train_kwargs["num_epochs"] == 5
