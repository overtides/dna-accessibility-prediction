# test_grid_search.py
# Tests for grid-search dataset splitting, hyperparameter combinations, and training workflow.

from unittest.mock import Mock

import torch

import grid_search


def make_dataset():
    class FakeDataset:
        def __init__(self, *args, **kwargs):
            self.pos_file = kwargs["pos_file"]
            self.neg_file = kwargs["neg_file"]

        def __len__(self):
            return 100

    return FakeDataset


def make_trainer():
    trainer = Mock()
    trainer.num_epochs = 5
    trainer.train_epoch.return_value = (0.5, 0.8)
    trainer.val_epoch.return_value = (0.4, 0.85)
    trainer.test_model.return_value = (0.3, 0.9)
    trainer.model = Mock()
    trainer.writer = Mock()
    return trainer


def setup_grid_search(monkeypatch, train_factory=None):
    monkeypatch.setattr(
        grid_search.SequenceProcessor,
        "calculate_length",
        lambda self, files: 100,
    )
    monkeypatch.setattr(grid_search, "SequenceDataset", make_dataset())
    monkeypatch.setattr(
        grid_search,
        "random_split",
        lambda dataset, sizes: [list(range(size)) for size in sizes],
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
        train_factory = lambda **kwargs: make_trainer()

    monkeypatch.setattr(grid_search, "Train", train_factory)


def test_grid_search_resolves_input_paths(monkeypatch):
    resolved = []

    monkeypatch.setattr(
        grid_search,
        "resolve_path",
        lambda path: resolved.append(path) or f"/resolved/{path}",
    )

    setup_grid_search(monkeypatch)

    grid_search.grid_search("positive.fa", "negative.fa")

    assert resolved == ["positive.fa", "negative.fa"]


def test_grid_search_runs_all_eight_combinations(monkeypatch):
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
        return make_trainer()

    monkeypatch.setattr(
        grid_search.SequenceProcessor,
        "calculate_length",
        lambda self, files: 100,
    )
    monkeypatch.setattr(grid_search, "SequenceDataset", make_dataset())
    monkeypatch.setattr(
        grid_search,
        "random_split",
        lambda dataset, sizes: [list(range(size)) for size in sizes],
    )
    monkeypatch.setattr(grid_search, "DataLoader", fake_loader)
    monkeypatch.setattr(grid_search, "Net", fake_model)
    monkeypatch.setattr(
        grid_search.torch.optim,
        "Adam",
        fake_optimizer,
    )
    monkeypatch.setattr(grid_search, "Train", fake_train)

    grid_search.grid_search()

    expected = {
        (lr, batch_size, kernel_size)
        for lr in [0.001, 0.01]
        for batch_size in [32, 64]
        for kernel_size in [5, 8]
    }

    actual = {
        (lr, batch_size, kernel_size)
        for lr in optimizer_calls
        for batch_size in [32, 64]
        for kernel_size in [5, 8]
    }

    assert len(model_calls) == 8
    assert len(optimizer_calls) == 8
    assert len(trainer_calls) == 8
    assert len(loader_calls) == 24

    actual_models = {kwargs["kernel_size"] for kwargs in model_calls}
    actual_learning_rates = set(optimizer_calls)
    actual_batch_sizes = {kwargs["batch_size"] for kwargs in loader_calls}

    assert actual_models == {5, 8}
    assert actual_learning_rates == {0.001, 0.01}
    assert actual_batch_sizes == {32, 64}

    assert expected == {
        (lr, bs, ks)
        for lr in actual_learning_rates
        for bs in actual_batch_sizes
        for ks in actual_models
    }


def test_grid_search_uses_expected_dataset_split(monkeypatch):
    split_mock = Mock(return_value=["train", "validation", "test"])
    captured = {}

    def fake_train(**kwargs):
        captured.update(kwargs)
        return make_trainer()

    setup_grid_search(monkeypatch, fake_train)
    monkeypatch.setattr(grid_search, "random_split", split_mock)

    grid_search.grid_search()

    split_mock.assert_called_once()
    assert split_mock.call_args.args[1] == [70, 15, 15]


def test_grid_search_runs_five_epochs_per_combination(monkeypatch):
    trainers = []

    def fake_train(**kwargs):
        trainer = make_trainer()
        trainers.append(trainer)
        return trainer

    setup_grid_search(monkeypatch, fake_train)

    grid_search.grid_search()

    assert len(trainers) == 8

    for trainer in trainers:
        assert trainer.train_epoch.call_count == 5
        assert trainer.val_epoch.call_count == 5
        assert trainer.test_model.call_count == 5
        assert trainer.save_best_model.call_count == 5
        assert trainer.plot_confusion_matrix.call_count == 5


def test_grid_search_logs_metrics_and_closes_writer(monkeypatch):
    trainers = []

    def fake_train(**kwargs):
        trainer = make_trainer()
        trainers.append(trainer)
        return trainer

    setup_grid_search(monkeypatch, fake_train)

    grid_search.grid_search()

    assert len(trainers) == 8

    for trainer in trainers:
        assert trainer.writer.add_graph.call_count == 1
        assert trainer.writer.add_scalar.call_count == 10
        assert trainer.writer.add_hparams.call_count == 1
        trainer.writer.close.assert_called_once()


def test_grid_search_creates_cpu_models_and_loaders(monkeypatch):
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
        return make_trainer()

    monkeypatch.setattr(
        grid_search.SequenceProcessor,
        "calculate_length",
        lambda self, files: 100,
    )
    monkeypatch.setattr(grid_search, "SequenceDataset", make_dataset())
    monkeypatch.setattr(
        grid_search,
        "random_split",
        lambda dataset, sizes: ["train", "validation", "test"],
    )
    monkeypatch.setattr(grid_search, "DataLoader", fake_loader)
    monkeypatch.setattr(grid_search, "Net", fake_model)
    monkeypatch.setattr(
        grid_search.torch.optim,
        "Adam",
        lambda *args, **kwargs: Mock(),
    )
    monkeypatch.setattr(grid_search, "Train", fake_train)

    grid_search.grid_search()

    assert len(model_calls) == 8
    assert len(loader_calls) == 24
    assert len(train_calls) == 8

    for model_kwargs in model_calls:
        assert model_kwargs["seq_len"] == 100
        assert model_kwargs["kernel_size"] in [5, 8]

    for _, loader_kwargs in loader_calls:
        assert loader_kwargs["num_workers"] == 4
        assert loader_kwargs["batch_size"] in [32, 64]

    for train_kwargs in train_calls:
        assert train_kwargs["device"] == torch.device("cpu")
        assert train_kwargs["num_epochs"] == 5