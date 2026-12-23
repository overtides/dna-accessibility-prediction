# test_evaluate.py
# Tests for evaluating saved checkpoints independently of the training pipeline.

import json
import random
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from modeling import evaluate
import modeling.checkpoints as checkpoints
from modeling.checkpoints import save_checkpoint
from modeling.evaluate import evaluate_checkpoint, evaluate_model
from modeling.model import Net

SEQ_LEN = 64


class FixedModel(torch.nn.Module):
    # Predicts class 1 when the input is positive.
    def forward(self, x):
        return torch.sigmoid(x * 10)


def test_evaluate_model_reports_all_metrics():
    inputs = torch.tensor([[-1.0], [1.0], [1.0], [-1.0]])
    labels = torch.tensor([0.0, 1.0, 0.0, 0.0])
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)

    result = evaluate_model(FixedModel(), loader)

    assert result["samples"] == 4
    assert result["accuracy"] == 0.75
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0
    assert result["confusion_matrix"] == [[2, 1], [0, 1]]
    assert result["loss"] > 0


def test_evaluate_model_confusion_matrix_has_fixed_shape_for_one_class():
    loader = DataLoader(TensorDataset(torch.ones(3, 1), torch.ones(3)), batch_size=3)

    assert evaluate_model(FixedModel(), loader)["confusion_matrix"] == [[0, 0], [0, 3]]


def test_evaluate_model_rejects_empty_loader():
    loader = DataLoader(TensorDataset(torch.empty(0, 1), torch.empty(0)), batch_size=1)

    with pytest.raises(ValueError, match="empty"):
        evaluate_model(FixedModel(), loader)


def write_fasta(path, chroms, seq_len=SEQ_LEN):
    rng = random.Random(0)
    lines = []

    for i, chrom in enumerate(chroms):
        lines.append(f">{chrom}:{i * 1000}-{i * 1000 + seq_len}")
        lines.append("".join(rng.choice("ACGT") for _ in range(seq_len)))

    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(evaluate, "resolve_path", lambda path: tmp_path / path)
    monkeypatch.setattr(checkpoints, "resolve_path", lambda path: tmp_path / path)
    monkeypatch.setattr(
        evaluate, "load_config",
        lambda path: SimpleNamespace(split=SimpleNamespace(val_chroms=["chr11"], test_chroms=["chr8"])),
    )

    (tmp_path / "runs").mkdir()
    write_fasta(tmp_path / "runs/final_pos.fa", ["chr1", "chr8", "chr8", "chr11"])
    write_fasta(tmp_path / "runs/final_neg.fa", ["chr2", "chr8", "chr11", "chr3"])

    ckpt_dir = tmp_path / "runs" / "Experiment_1" / "checkpoints"
    save_checkpoint(ckpt_dir / "best.pth", Net(seq_len=SEQ_LEN, kernel_size=5), epoch=2)

    return tmp_path


def test_evaluate_checkpoint_by_experiment_name(project):
    report = evaluate.evaluate_checkpoint("Experiment_1", device=torch.device("cpu"))

    assert report["split"] == "test"
    assert report["samples"] == 3          # chr8 sequences only
    assert report["checkpoint_epoch"] == 2
    assert 0 <= report["accuracy"] <= 1

    saved = json.loads((project / "runs/Experiment_1/evaluation_best_test.json").read_text())
    assert saved["samples"] == 3


@pytest.mark.parametrize("split, expected", [("val", 2), ("train", 3), ("all", 8)])
def test_evaluate_checkpoint_splits(project, split, expected):
    report = evaluate.evaluate_checkpoint("Experiment_1", split=split, device=torch.device("cpu"))

    assert report["samples"] == expected


def test_evaluate_checkpoint_custom_output_path(project):
    evaluate.evaluate_checkpoint("Experiment_1", device=torch.device("cpu"), output="out/report.json")

    assert (project / "out/report.json").is_file()
    assert not (project / "runs/Experiment_1/evaluation_best_test.json").exists()


def test_evaluate_checkpoint_rejects_wrong_sequence_length(project):
    write_fasta(project / "runs/final_pos.fa", ["chr8", "chr8"], seq_len=SEQ_LEN + 10)
    write_fasta(project / "runs/final_neg.fa", ["chr8", "chr8"], seq_len=SEQ_LEN + 10)

    with pytest.raises(ValueError, match="expects sequences of length"):
        evaluate.evaluate_checkpoint("Experiment_1", device=torch.device("cpu"))


def test_evaluate_checkpoint_rejects_empty_split(project):
    write_fasta(project / "runs/final_pos.fa", ["chr1", "chr2"])
    write_fasta(project / "runs/final_neg.fa", ["chr3", "chr4"])

    with pytest.raises(ValueError, match="split is empty"):
        evaluate.evaluate_checkpoint("Experiment_1", device=torch.device("cpu"))


def test_evaluate_checkpoint_supports_legacy_checkpoints(project):
    legacy_dir = project / "runs" / "Old" / "checkpoints"
    legacy_dir.mkdir(parents=True)
    torch.save(Net(seq_len=SEQ_LEN, kernel_size=5).state_dict(), legacy_dir / "best_epoch4.pth")

    with pytest.raises(ValueError, match="pass them explicitly"):
        evaluate.evaluate_checkpoint("Old", device=torch.device("cpu"))

    report = evaluate.evaluate_checkpoint("Old", seq_len=SEQ_LEN, kernel_size=5, device=torch.device("cpu"))
    assert report["samples"] == 3
    assert report["checkpoint_epoch"] is None