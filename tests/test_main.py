# test_main.py
# Tests for main pipeline helpers, file handling, dataset balancing, seeding, and startup.

import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from torch.utils.data import TensorDataset

import main
from config import Config


def write_fasta(path, sequences):
    records = [
        SeqRecord(Seq(sequence), id=f"seq{i}", description="")
        for i, sequence in enumerate(sequences)
    ]
    SeqIO.write(records, path, "fasta")


def test_get_sequences_from_bed_runs_bedtools(tmp_path, monkeypatch):
    fasta = tmp_path / "reference.fa"
    bed = tmp_path / "regions.bed"
    output = tmp_path / "output.fa"

    fasta.touch()
    bed.touch()

    run = Mock()
    monkeypatch.setattr(main.subprocess, "run", run)

    main.get_sequences_from_bed(fasta, bed, output)

    run.assert_called_once()
    args, kwargs = run.call_args
    assert args[0][:3] == ["bedtools", "getfasta", "-fi"]
    assert kwargs["check"] is True
    assert output.parent.exists()


def test_get_sequences_from_bed_missing_reference(tmp_path):
    bed = tmp_path / "regions.bed"
    bed.touch()

    with pytest.raises(FileNotFoundError, match="Reference genome not found"):
        main.get_sequences_from_bed(tmp_path / "missing.fa", bed, tmp_path / "out.fa")


def test_get_sequences_from_bed_missing_bed_file(tmp_path):
    fasta = tmp_path / "reference.fa"
    fasta.touch()

    with pytest.raises(FileNotFoundError, match="BED file not found"):
        main.get_sequences_from_bed(fasta, tmp_path / "missing.bed", tmp_path / "out.fa")


def test_clip_bed_and_extract_calls_preprocessor(monkeypatch, tmp_path):
    clipped = tmp_path / "clipped.bed"
    raw_fasta = tmp_path / "raw.fa"

    preprocessor = Mock()
    preprocessor.clean_bed.return_value = clipped

    monkeypatch.setattr(main, "resolve_path", lambda path: raw_fasta)

    result_bed, result_fasta = main.clip_bed_and_extract("input.bed", preprocessor)

    preprocessor.clean_bed.assert_called_once_with("input.bed")
    preprocessor.extract_sequences.assert_called_once_with(clipped, raw_fasta)
    assert result_bed == clipped
    assert result_fasta == raw_fasta


def test_create_final_dataset_combines_experiment_fastas(tmp_path, monkeypatch):
    monkeypatch.setattr(
        main,
        "resolve_path",
        lambda path: tmp_path / Path(path).name,
    )

    write_fasta(tmp_path / "exp1_pos.fa", ["AAAA", "CCCC"])
    write_fasta(tmp_path / "exp1_neg.fa", ["TTTT"])
    write_fasta(tmp_path / "exp2_pos.fa", ["GGGG"])
    write_fasta(tmp_path / "exp2_neg.fa", ["ACAC", "TGTG"])

    main.create_final_dataset(exp_count=2, pos_total=10, neg_total=10)

    positives = list(SeqIO.parse(tmp_path / "final_pos.fa", "fasta"))
    negatives = list(SeqIO.parse(tmp_path / "final_neg.fa", "fasta"))

    assert len(positives) == 3
    assert len(negatives) == 3


def test_create_final_dataset_respects_maximum_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(
        main,
        "resolve_path",
        lambda path: tmp_path / Path(path).name,
    )

    write_fasta(tmp_path / "exp1_pos.fa", ["AAAA", "CCCC", "GGGG"])
    write_fasta(tmp_path / "exp1_neg.fa", ["TTTT", "ACAC", "TGTG"])

    main.create_final_dataset(exp_count=1, pos_total=2, neg_total=1)

    assert len(list(SeqIO.parse(tmp_path / "final_pos.fa", "fasta"))) == 2
    assert len(list(SeqIO.parse(tmp_path / "final_neg.fa", "fasta"))) == 1


def test_pad_or_trim_fasta_biopython_pads_and_trims(tmp_path):
    input_file = tmp_path / "input.fa"
    output_file = tmp_path / "output.fa"

    write_fasta(input_file, ["ACG", "ACGTAC"])

    main.pad_or_trim_fasta_biopython(input_file, output_file, X=4)

    sequences = [str(record.seq) for record in SeqIO.parse(output_file, "fasta")]
    assert sequences == ["ACGN", "ACGT"]


def test_pad_or_trim_fasta_biopython_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="FASTA file not found"):
        main.pad_or_trim_fasta_biopython(
            tmp_path / "missing.fa",
            tmp_path / "output.fa",
            X=4,
        )


def test_balance_dataset_limits_each_class():
    inputs = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    labels = torch.tensor([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    dataset = TensorDataset(inputs, labels)

    balanced = main.balance_dataset(dataset, neg_count=2)

    balanced_labels = [int(dataset[i][1]) for i in balanced.indices]
    assert balanced_labels.count(1) == 2
    assert balanced_labels.count(0) == 2
    assert len(balanced) == 4


def test_balance_dataset_keeps_available_samples():
    inputs = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    labels = torch.tensor([1, 1, 1, 0])
    dataset = TensorDataset(inputs, labels)

    balanced = main.balance_dataset(dataset, neg_count=5)

    balanced_labels = [int(dataset[i][1]) for i in balanced.indices]
    assert balanced_labels.count(1) == 3
    assert balanced_labels.count(0) == 1


def test_set_seed_reproduces_random_values():
    main.set_seed(123)
    first = (random.random(), np.random.rand(), torch.rand(1).item())

    main.set_seed(123)
    second = (random.random(), np.random.rand(), torch.rand(1).item())

    assert first == second


def test_set_seed_accepts_none():
    main.set_seed(None)


def test_main_starts_preprocessing(tmp_path, monkeypatch):
    cfg = Config()
    setup_error = RuntimeError("stop after startup")

    preprocessor = Mock()
    preprocessor.setup.side_effect = setup_error

    monkeypatch.setattr(main, "load_config", lambda path: cfg)
    monkeypatch.setattr(main, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main, "save_config", Mock())
    monkeypatch.setattr(main, "GenomicPreprocessor", lambda path: preprocessor)

    with pytest.raises(RuntimeError, match="stop after startup"):
        main.main("test-config.json")

    main.save_config.assert_called_once_with(cfg, tmp_path / "runs" / "config_used.json")
    preprocessor.setup.assert_called_once()


def test_main_runs_complete_pipeline(tmp_path, monkeypatch):
    cfg = Config()
    cfg.beds = ["standard.bed"]
    cfg.cross_tissue_beds = ["blood.bed", "body_fluid.bed"]
    cfg.experiments = cfg.experiments[:2]
    cfg.num_workers = 0

    for exp in cfg.experiments:
        exp.epochs = 1

    monkeypatch.setattr(main, "load_config", lambda path: cfg)
    monkeypatch.setattr(main, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(main, "set_seed", lambda seed: None)
    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main, "save_config", Mock())
    monkeypatch.setattr(main, "save_run_record", Mock())
    monkeypatch.setattr(main, "create_final_dataset", Mock())

    preprocessor = Mock()
    preprocessor.generate_sliding_windows.side_effect = [
        tmp_path / "blood_neg.bed",
        tmp_path / "body_neg.bed",
    ]

    monkeypatch.setattr(
        main,
        "GenomicPreprocessor",
        lambda path: preprocessor,
    )

    monkeypatch.setattr(
        main,
        "clip_bed_and_extract",
        lambda bed, pre: (
            tmp_path / f"{Path(bed).stem}_clipped.bed",
            tmp_path / f"{Path(bed).stem}_raw.fa",
        ),
    )

    class FakePipeline:
        def __init__(self, preprocessor, reference_fastas, pre_cfg):
            self.reference_fastas = reference_fastas

        def run(self, bed_file, exp_id, raw_fasta):
            return 100

    monkeypatch.setattr(main, "ExperimentPipeline", FakePipeline)

    monkeypatch.setattr(
        main,
        "resolve_path",
        lambda path: tmp_path / Path(path),
    )

    monkeypatch.setattr(
        main,
        "pad_or_trim_fasta_biopython",
        Mock(),
    )

    def fake_parse(fasta_file, *args, **kwargs):
        if "final_pos" in str(fasta_file):
            records = [
                SimpleNamespace(id="chr1:0-100", seq="A" * 100),
                SimpleNamespace(id="chr11:0-100", seq="C" * 100),
            ]
        else:
            records = [
                SimpleNamespace(id="chr2:0-100", seq="G" * 100),
                SimpleNamespace(id="chr11:0-100", seq="T" * 100),
            ]
        return iter(records)

    monkeypatch.setattr(
        main.SeqIO,
        "parse",
        fake_parse,
    )

    class FakeDataset:
        def __init__(self, *args, **kwargs):
            self.labels = [1, 1, 0, 0]
            self.indices = list(range(len(self.labels)))

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            return torch.zeros(4, 100), self.labels[index]

    monkeypatch.setattr(main, "SequenceDataset", FakeDataset)
    monkeypatch.setattr(
        main,
        "balance_dataset",
        lambda dataset, count: dataset,
    )

    loader_calls = []

    def fake_dataloader(dataset, **kwargs):
        loader_calls.append((dataset, kwargs))
        return Mock()

    monkeypatch.setattr(main, "DataLoader", fake_dataloader)

    models = []

    def fake_net(seq_len, kernel_size):
        model = NetForTest()
        models.append((seq_len, kernel_size))
        return model

    class NetForTest(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, x):
            return self.linear(x)

    monkeypatch.setattr(main, "Net", fake_net)

    trainers = []

    class FakeTrainer:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            self.num_epochs = kwargs["num_epochs"]
            self.exp_dir = tmp_path / "runs" / kwargs["exp_name"]
            self.exp_dir.mkdir(parents=True, exist_ok=True)
            self.writer = Mock()
            self.train_epoch = Mock(return_value=(0.5, 0.8))
            self.val_epoch = Mock(return_value=(0.4, 0.85))
            self.test_model = Mock(return_value=(0.3, 0.9))
            self.save_best_model = Mock()
            self.graph_metrics = Mock()
            self.graph_f1 = Mock()
            self.plot_best_confusion_matrix = Mock()
            trainers.append(self)

    monkeypatch.setattr(main, "Train", FakeTrainer)

    main.main("test-config.json")

    # Configuration and preprocessing.
    main.save_config.assert_called_once()
    preprocessor.setup.assert_called_once()

    # Standard and cross-tissue preprocessing.
    assert len(models) == 2
    assert main.create_final_dataset.call_count == 1
    assert preprocessor.generate_sliding_windows.call_count == 2
    assert preprocessor.extract_sequences.call_count == 2

    # Exp5 FASTA files are padded or trimmed.
    assert main.pad_or_trim_fasta_biopython.call_count == 4

    # Chromosome splitting and DataLoader creation.
    assert len(loader_calls) == 6

    # Both experiments complete one training epoch.
    assert len(trainers) == 2

    for trainer in trainers:
        trainer.train_epoch.assert_called_once_with(0)
        trainer.test_model.assert_called_once()
        trainer.save_best_model.assert_called_once()
        trainer.graph_metrics.assert_called_once()
        trainer.graph_f1.assert_called_once()
        trainer.plot_best_confusion_matrix.assert_called_once()
        trainer.writer.close.assert_called_once()

    # Only the standard experiment has a validation loader.
    assert trainers[0].val_epoch.call_count == 1
    assert trainers[1].val_epoch.call_count == 1

    # Results are saved for both experiments.
    assert main.save_run_record.call_count == 2
