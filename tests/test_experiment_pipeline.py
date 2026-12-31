# test_experiment_pipeline.py
# Tests for standard and cross-cell-type experiment pipeline workflows.

from pathlib import Path
from unittest.mock import Mock, call

import experiment_pipeline
from experiment_pipeline import ExperimentPipeline


def make_pipeline(tmp_path, monkeypatch, sequence_length=100):
    monkeypatch.setattr(
        experiment_pipeline,
        "resolve_path",
        lambda path: tmp_path / Path(path),
    )

    preprocessor = Mock()
    preprocessor.clean_bed.return_value = tmp_path / "clean.bed"
    preprocessor.generate_sliding_windows.return_value = tmp_path / "negative.bed"

    sequence_processor = Mock()
    sequence_processor.calculate_length.return_value = sequence_length

    monkeypatch.setattr(
        experiment_pipeline,
        "SequenceProcessor",
        lambda: sequence_processor,
    )

    config = Mock()
    config.max_positives = 50
    config.max_negatives = 40

    pipeline = ExperimentPipeline(
        preprocessor,
        ["reference1.fa", "reference2.fa"],
        config,
    )

    return pipeline, preprocessor, sequence_processor


def test_init_calculates_sequence_length(tmp_path, monkeypatch):
    pipeline, _, sequence_processor = make_pipeline(
        tmp_path, monkeypatch, sequence_length=150
    )

    sequence_processor.calculate_length.assert_called_once_with(
        ["reference1.fa", "reference2.fa"]
    )
    assert pipeline.X == 150


def test_run_calls_preprocessing_steps(tmp_path, monkeypatch):
    pipeline, preprocessor, sequence_processor = make_pipeline(
        tmp_path, monkeypatch
    )

    result = pipeline.run("input.bed", 1, "raw.fa")

    preprocessor.clean_bed.assert_called_once_with("input.bed")
    sequence_processor.trim_and_filter.assert_any_call(
        "raw.fa",
        tmp_path / "runs/exp1_pos.fa",
        100,
        max_sequences=50,
    )

    sequence_processor.trim_and_filter.assert_any_call(
        tmp_path / "runs/exp1_neg_raw.fa",
        tmp_path / "runs/exp1_neg.fa",
        100,
        max_sequences=40,
    )

    sequence_processor.verify.assert_called_once_with(
        tmp_path / "runs/exp1_pos.fa",
        100,
    )

    preprocessor.generate_sliding_windows.assert_called_once_with(
        tmp_path / "clean.bed",
        100,
        max_negatives=40,
    )

    preprocessor.extract_sequences.assert_called_once_with(
        tmp_path / "negative.bed",
        tmp_path / "runs/exp1_neg_raw.fa",
    )

    assert result == 100


def test_run_uses_experiment_id_in_output_paths(tmp_path, monkeypatch):
    pipeline, preprocessor, sequence_processor = make_pipeline(
        tmp_path, monkeypatch
    )

    pipeline.run("input.bed", 3, "raw.fa")

    sequence_processor.trim_and_filter.assert_any_call(
        "raw.fa",
        tmp_path / "runs/exp3_pos.fa",
        100,
        max_sequences=50,
    )

    sequence_processor.trim_and_filter.assert_any_call(
        tmp_path / "runs/exp3_neg_raw.fa",
        tmp_path / "runs/exp3_neg.fa",
        100,
        max_sequences=40,
    )

    preprocessor.extract_sequences.assert_called_once_with(
        tmp_path / "negative.bed",
        tmp_path / "runs/exp3_neg_raw.fa",
    )

def test_run_returns_sequence_length(tmp_path, monkeypatch):
    pipeline, _, _ = make_pipeline(
        tmp_path, monkeypatch, sequence_length=250
    )

    assert pipeline.run("input.bed", 1, "raw.fa") == 250


def test_cross_cell_type_run_calls_preprocessing_steps(tmp_path, monkeypatch):
    pipeline, preprocessor, sequence_processor = make_pipeline(
        tmp_path, monkeypatch
    )

    result = pipeline.cross_cell_type_run(
        "train.bed",
        "train.fa",
        "test.fa",
        5,
    )

    preprocessor.clean_bed.assert_called_once_with("train.bed")

    sequence_processor.trim_and_filter.assert_any_call(
        "train.fa",
        tmp_path / "runs/exp5_pos.fa",
        100,
        max_sequences=50,
    )
    sequence_processor.trim_and_filter.assert_any_call(
        "test.fa",
        tmp_path / "runs/exp5_test_pos.fa",
        100,
        max_sequences=50,
    )
    sequence_processor.trim_and_filter.assert_any_call(
        tmp_path / "runs/exp5_neg_raw.fa",
        tmp_path / "runs/exp5_neg.fa",
        100,
        max_sequences=40,
    )

    sequence_processor.verify.assert_any_call(
        tmp_path / "runs/exp5_pos.fa", 100
    )
    sequence_processor.verify.assert_any_call(
        tmp_path / "runs/exp5_test_pos.fa", 100
    )

    preprocessor.generate_sliding_windows.assert_called_once_with(
        tmp_path / "clean.bed",
        100,
        max_negatives=40,
    )

    preprocessor.extract_sequences.assert_called_once_with(
        tmp_path / "negative.bed",
        tmp_path / "runs/exp5_neg_raw.fa",
    )
    
    assert result == (
        tmp_path / "runs/exp5_pos.fa",
        tmp_path / "runs/exp5_neg.fa",
        tmp_path / "runs/exp5_test_pos.fa",
    )

def test_cross_cell_type_run_uses_experiment_id_in_paths(tmp_path, monkeypatch):
    pipeline, preprocessor, sequence_processor = make_pipeline(tmp_path, monkeypatch)

    result = pipeline.cross_cell_type_run(
        "train.bed",
        "train.fa",
        "test.fa",
        2,
    )

    assert result == (
        tmp_path / "runs/exp2_pos.fa",
        tmp_path / "runs/exp2_neg.fa",
        tmp_path / "runs/exp2_test_pos.fa",
    )

    preprocessor.extract_sequences.assert_called_once_with(
        tmp_path / "negative.bed",
        tmp_path / "runs/exp2_neg_raw.fa",
    )

    sequence_processor.trim_and_filter.assert_any_call(
        tmp_path / "runs/exp2_neg_raw.fa",
        tmp_path / "runs/exp2_neg.fa",
        100,
        max_sequences=40,
    )


def test_run_propagates_preprocessing_errors(tmp_path, monkeypatch):
    pipeline, preprocessor, sequence_processor = make_pipeline(
        tmp_path, monkeypatch
    )
    preprocessor.clean_bed.side_effect = RuntimeError("BED processing failed")

    try:
        pipeline.run("input.bed", 1, "raw.fa")
        assert False, "Expected preprocessing error"
    except RuntimeError as error:
        assert str(error) == "BED processing failed"

    sequence_processor.trim_and_filter.assert_not_called()


def test_cross_cell_type_run_propagates_sequence_errors(tmp_path, monkeypatch):
    pipeline, _, sequence_processor = make_pipeline(
        tmp_path, monkeypatch
    )
    sequence_processor.verify.side_effect = ValueError("Invalid FASTA")

    try:
        pipeline.cross_cell_type_run(
            "train.bed",
            "train.fa",
            "test.fa",
            5,
        )
        assert False, "Expected sequence validation error"
    except ValueError as error:
        assert str(error) == "Invalid FASTA"
