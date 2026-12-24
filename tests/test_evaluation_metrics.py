# test_evaluation_metrics.py
# Tests for training and validation loss, accuracy, precision, recall, and metric plotting.

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

import modeling.train as train_module
from modeling.train import Train


class TinyModel(nn.Module):
    """Simple model that produces predictable binary probabilities."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(5.0))

    def forward(self, x):
        return torch.sigmoid(x * self.weight)


@pytest.fixture
def trainer(tmp_path, monkeypatch):
    monkeypatch.setattr(train_module, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(
        train_module,
        "resolve_path",
        lambda path: path
    )

    inputs = torch.tensor([[-1.0], [1.0], [-1.0], [1.0]])
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])

    dataset = TensorDataset(inputs, labels)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    instance = Train(
        model=model,
        train_loader=loader,
        val_loader=loader,
        optimizer=optimizer,
        num_epochs=2,
        device=torch.device("cpu"),
        exp_name="TestExperiment"
    )

    yield instance

    instance.writer.close()


def test_compute_epoch_returns_loss_and_accuracy(trainer):
    loss, accuracy = trainer.compute_epoch(
        trainer.train_loader,
        train=False
    )

    assert isinstance(loss, float)
    assert isinstance(accuracy, float)
    assert loss >= 0
    assert accuracy == 1.0


def test_compute_epoch_calculates_correct_accuracy(trainer):
    _, accuracy = trainer.compute_epoch(
        trainer.train_loader,
        train=False
    )

    assert accuracy == 1.0


def test_compute_epoch_returns_loss_for_perfect_predictions(trainer):
    loss, _ = trainer.compute_epoch(
        trainer.train_loader,
        train=False
    )

    assert loss < 0.01


def test_compute_epoch_sets_model_to_training_mode(trainer):
    trainer.compute_epoch(trainer.train_loader, train=True)

    assert trainer.model.training


def test_compute_epoch_sets_model_to_evaluation_mode(trainer):
    trainer.compute_epoch(trainer.train_loader, train=False)

    assert not trainer.model.training


def test_train_epoch_stores_metrics(trainer):
    loss, accuracy = trainer.train_epoch(epoch=0)

    assert trainer.train_losses == [loss]
    assert trainer.train_accuracies == [accuracy]


def test_val_epoch_stores_metrics(trainer):
    loss, accuracy = trainer.val_epoch(epoch=0)

    assert trainer.val_losses == [loss]
    assert trainer.val_accuracies == [accuracy]


def test_val_epoch_returns_none_without_validation_loader(trainer):
    trainer.val_loader = None

    loss, accuracy = trainer.val_epoch(epoch=0)

    assert loss is None
    assert accuracy is None


def test_test_model_returns_loss_and_accuracy(trainer):
    loss, accuracy = trainer.test_model(trainer.train_loader)

    assert isinstance(loss, float)
    assert isinstance(accuracy, float)
    assert loss >= 0
    assert accuracy == 1.0


def test_plot_confusion_matrix_calculates_precision_and_recall(trainer):
    precision, recall, f1, mcc = trainer.plot_confusion_matrix(
        trainer.train_loader,
        exp_name="TestExperiment"
    )

    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(1.0)
    assert f1 == pytest.approx(1.0)


def test_plot_confusion_matrix_saves_output(trainer, tmp_path):
    trainer.plot_confusion_matrix(
        trainer.train_loader,
        exp_name="TestExperiment"
    )

    output_file = trainer.exp_dir / "confusion_matrix.png"

    assert output_file.exists()
    assert output_file.stat().st_size > 0


def test_graph_metrics_saves_output(trainer, tmp_path):
    trainer.train_epoch(epoch=0)
    trainer.val_epoch(epoch=0)

    trainer.graph_metrics(exp_name="TestExperiment")

    output_file = trainer.exp_dir / "metrics.png"

    assert output_file.exists()
    assert output_file.stat().st_size > 0


def test_confusion_matrix_returns_zero_precision_and_recall_when_no_positive_predictions(trainer):
    inputs = torch.tensor([[-1.0], [-1.0]])
    labels = torch.tensor([0.0, 1.0])

    loader = DataLoader(
        TensorDataset(inputs, labels),
        batch_size=2
    )

    precision, recall, f1, mcc = trainer.plot_confusion_matrix(
        loader,
        exp_name="NoPositivePredictions"
    )

    assert precision == 0.0
    assert recall == 0.0
    assert f1 == 0.0

def test_f1_score_calculation():
    labels = [1, 1, 0, 0]
    predictions = [1, 0, 1, 0]

    assert f1_score(labels, predictions, zero_division=0) == 0.5