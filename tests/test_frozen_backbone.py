# test_frozen_backbone.py
# Tests for frozen-backbone checkpoint selection, seeding, and training workflow.

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import Subset

import frozen_backbone


def test_set_seed_reproduces_random_values():
    import random
    import numpy as np

    frozen_backbone.set_seed(42)
    first = (random.random(), np.random.rand(), torch.rand(1).item())

    frozen_backbone.set_seed(42)
    second = (random.random(), np.random.rand(), torch.rand(1).item())

    assert first == second


def test_set_seed_accepts_none():
    assert frozen_backbone.set_seed(None) is None


def test_find_best_model_returns_latest_checkpoint(tmp_path, monkeypatch):
    checkpoints = [
        tmp_path / "best_Experiment_1_epoch1.pth",
        tmp_path / "best_Experiment_1_epoch3.pth",
        tmp_path / "best_Experiment_1_epoch2.pth",
    ]

    for checkpoint in checkpoints:
        checkpoint.touch()

    monkeypatch.setattr(
        frozen_backbone,
        "resolve_path",
        lambda path: tmp_path / Path(path).name,
    )
    monkeypatch.setattr(
        frozen_backbone.glob,
        "glob",
        lambda pattern: [str(path) for path in checkpoints],
    )

    result = frozen_backbone.find_best_model("Experiment_1")

    assert result == str(checkpoints[1])


def test_find_best_model_raises_when_no_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(
        frozen_backbone,
        "resolve_path",
        lambda path: tmp_path / Path(path).name,
    )
    monkeypatch.setattr(
        frozen_backbone.glob,
        "glob",
        lambda pattern: [],
    )

    with pytest.raises(FileNotFoundError, match="No checkpoint found"):
        frozen_backbone.find_best_model("Experiment_1")

def test_main_rejects_empty_extracted_fasta(tmp_path, monkeypatch):
    config = SimpleNamespace(
        seed=None,
        frozen=SimpleNamespace(
            bed_file="new_tissue.bed",
            exp_name="FrozenBackbone",
            kernel_size=5,
            epochs=1,
            batch_size=4,
            learning_rate=0.001,
            pretrained_exp_name="Experiment_1",
        ),
        preprocessing=SimpleNamespace(
            reference_genome="reference.fa",
            max_negatives=10,
            balance_count=10,
        ),
        split=SimpleNamespace(
            val_chroms=["chr11"],
            test_chroms=["chr8"],
        ),
        num_workers=0,
    )

    monkeypatch.setattr(frozen_backbone, "load_config", lambda path: config)
    monkeypatch.setattr(frozen_backbone, "set_seed", lambda seed: None)
    monkeypatch.setattr(frozen_backbone, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(frozen_backbone, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(frozen_backbone, "save_config", Mock())
    monkeypatch.setattr(
        frozen_backbone,
        "resolve_path",
        lambda path: tmp_path / Path(path),
    )

    preprocessor = Mock()
    preprocessor.genome_file = tmp_path / "genome.genome"
    preprocessor.genome = tmp_path / "reference.fa"

    monkeypatch.setattr(
        frozen_backbone,
        "GenomicPreprocessor",
        lambda genome: preprocessor,
    )

    def fake_subprocess_run(args, **kwargs):
        stdout = kwargs.get("stdout")
        if stdout is not None:
            stdout.write("chr1\t0\t100\n")
        return Mock()

    monkeypatch.setattr(
        frozen_backbone.subprocess,
        "run",
        fake_subprocess_run,
    )

    monkeypatch.setattr(
        frozen_backbone.SeqIO,
        "parse",
        lambda *args, **kwargs: iter([]),
    )

    with pytest.raises(
        ValueError,
        match="No sequences found in the extracted FASTA file",
    ):
        frozen_backbone.main()

    preprocessor.setup.assert_called_once()


def test_main_loads_config_and_starts_preprocessing(tmp_path, monkeypatch):
    config = SimpleNamespace(
        seed=42,
        frozen=SimpleNamespace(
            bed_file="new_tissue.bed",
            exp_name="FrozenBackbone",
            kernel_size=5,
            epochs=1,
            batch_size=4,
            learning_rate=0.001,
            pretrained_exp_name="Experiment_1",
        ),
        preprocessing=SimpleNamespace(
            reference_genome="reference.fa",
            max_positives=10,
            max_negatives=10,
            balance_count=10,
        ),
        split=SimpleNamespace(
            val_chroms=["chr11"],
            test_chroms=["chr8"],
        ),
        num_workers=0,
    )

    load_config_mock = Mock(return_value=config)
    set_seed_mock = Mock()
    save_config_mock = Mock()

    monkeypatch.setattr(frozen_backbone, "load_config", load_config_mock)
    monkeypatch.setattr(frozen_backbone, "set_seed", set_seed_mock)
    monkeypatch.setattr(
        frozen_backbone,
        "get_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(frozen_backbone, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(frozen_backbone, "save_config", save_config_mock)
    monkeypatch.setattr(
        frozen_backbone,
        "resolve_path",
        lambda path: tmp_path / Path(path),
    )

    preprocessor = Mock()
    preprocessor.genome_file = tmp_path / "genome.genome"
    preprocessor.genome = tmp_path / "reference.fa"

    monkeypatch.setattr(
        frozen_backbone,
        "GenomicPreprocessor",
        lambda genome: preprocessor,
    )

    def fake_subprocess_run(args, **kwargs):
        stdout = kwargs.get("stdout")
        if stdout is not None:
            stdout.write("chr1\t0\t100\n")
        return Mock()

    monkeypatch.setattr(
        frozen_backbone.subprocess,
        "run",
        fake_subprocess_run,
    )

    def fake_parse(fasta_file, *args, **kwargs):
        if "frozen_pos" in str(fasta_file):
            records = [
                SimpleNamespace(id="chr1:0-100", seq="A" * 100),
                SimpleNamespace(id="chr11:0-100", seq="C" * 100),
            ]
        else:
            records = [
                SimpleNamespace(id="chr2:0-100", seq="G" * 100),
                SimpleNamespace(id="chr8:0-100", seq="T" * 100),
            ]
        return iter(records)

    monkeypatch.setattr(
        frozen_backbone.SeqIO,
        "parse",
        fake_parse,
    )

    preprocessor.generate_sliding_windows.return_value = tmp_path / "negative.bed"

    class FakeDataset:
        def __init__(self, *args, **kwargs):
            self.labels = [1, 1, 0, 0]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            return torch.zeros(4, 100), self.labels[index]

    monkeypatch.setattr(frozen_backbone, "SequenceDataset", FakeDataset)
    monkeypatch.setattr(
        frozen_backbone,
        "balance_dataset",
        lambda dataset, count: Subset(dataset, list(range(len(dataset)))),
    )

    find_model_mock = Mock(return_value="checkpoint.pth")
    monkeypatch.setattr(
        frozen_backbone,
        "find_best_model",
        find_model_mock,
    )

    model = frozen_backbone.Net(seq_len=100, kernel_size=5)
    model_mock = Mock(wraps=model)
    model_mock.to.return_value = model_mock
    model_mock.parameters = model.parameters
    model_mock.named_parameters = model.named_parameters
    model_mock.load_state_dict = Mock()

    monkeypatch.setattr(
        frozen_backbone,
        "Net",
        Mock(return_value=model_mock),
    )

    load_checkpoint_mock = Mock(return_value={"model_state_dict": {}})
    monkeypatch.setattr(
        frozen_backbone,
        "load_checkpoint",
        load_checkpoint_mock,
    )

    monkeypatch.setattr(
        frozen_backbone.nn.init,
        "kaiming_normal_",
        Mock(),
    )
    monkeypatch.setattr(
        frozen_backbone.nn.init,
        "zeros_",
        Mock(),
    )

    trainer = Mock()
    trainer.model = model_mock
    trainer.num_epochs = 1
    trainer.exp_dir = tmp_path / "runs" / "FrozenBackbone"
    trainer.exp_dir.mkdir(parents=True, exist_ok=True)
    trainer.train_epoch.return_value = (0.5, 0.8)
    trainer.val_epoch.return_value = (0.4, 0.85)
    trainer.test_model.return_value = (0.3, 0.9)

    train_mock = Mock(return_value=trainer)
    monkeypatch.setattr(frozen_backbone, "Train", train_mock)

    save_record_mock = Mock()
    monkeypatch.setattr(
        frozen_backbone,
        "save_run_record",
        save_record_mock,
    )

    sequence_processor = Mock()

    def fake_trim_and_filter(input_fasta, output_fasta, seq_len, max_sequences=None):
        output_fasta = Path(output_fasta)
        output_fasta.parent.mkdir(parents=True, exist_ok=True)
        output_fasta.touch()

    sequence_processor.trim_and_filter.side_effect = fake_trim_and_filter

    monkeypatch.setattr(
        frozen_backbone,
        "SequenceProcessor",
        Mock(return_value=sequence_processor),
    )

    frozen_backbone.main("test_config.json")

    load_config_mock.assert_called_once_with("test_config.json")
    set_seed_mock.assert_called_once_with(42)
    save_config_mock.assert_called_once()
    preprocessor.setup.assert_called_once()

    find_model_mock.assert_any_call("Experiment_1")
    find_model_mock.assert_any_call("FrozenBackbone")
    assert find_model_mock.call_count == 2
    assert load_checkpoint_mock.call_count == 2
    load_checkpoint_mock.assert_any_call(
        "checkpoint.pth",
        device=torch.device("cpu"),
    )
    assert sequence_processor.trim_and_filter.call_count == 2

    preprocessor.generate_sliding_windows.assert_called_once()
    preprocessor.extract_sequences.assert_called_once()

    train_mock.assert_called_once()
    save_record_mock.assert_called_once()

    trainer.train_epoch.assert_called_once_with(0)
    trainer.val_epoch.assert_called_once_with(0)
    trainer.test_model.assert_called_once()
    trainer.save_best_model.assert_called_once()
    trainer.plot_confusion_matrix.assert_not_called()
    trainer.plot_best_confusion_matrix.assert_called_once()
    trainer.writer.close.assert_called_once()