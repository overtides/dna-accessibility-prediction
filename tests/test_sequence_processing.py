# test_sequence_processing.py
# Tests for FASTA sequence processing, dataset creation, labels, and one-hot encoding.

import random

import pytest
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from preprocessing.sequence_processor import SequenceProcessor
from modeling.custom_dataloader import (
    read_sequences,
    create_labels_and_sequences,
    SequenceDataset,
)


@pytest.fixture
def fasta_files(tmp_path):
    pos = tmp_path / "positive.fa"
    neg = tmp_path / "negative.fa"

    pos.write_text(
        ">pos1\nACGT\n"
        ">pos2\nTGCA\n"
    )

    neg.write_text(
        ">neg1\nAAAA\n"
        ">neg2\nCCCC\n"
    )

    return pos, neg


# -------------------- SequenceProcessor tests --------------------


def test_calculate_length(fasta_files):
    pos, neg = fasta_files
    processor = SequenceProcessor()

    result = processor.calculate_length([pos, neg])

    assert result == 4


def test_calculate_length_rounds_average(tmp_path):
    fasta = tmp_path / "sequences.fa"
    fasta.write_text(
        ">seq1\nAAAA\n"
        ">seq2\nAAAAAA\n"
    )

    processor = SequenceProcessor()

    assert processor.calculate_length([fasta]) == 5


def test_calculate_length_raises_for_missing_file(tmp_path):
    processor = SequenceProcessor()

    with pytest.raises(FileNotFoundError, match="FASTA file not found"):
        processor.calculate_length([tmp_path / "missing.fa"])


def test_calculate_length_raises_when_no_sequences(tmp_path):
    fasta = tmp_path / "empty.fa"
    fasta.write_text("")

    processor = SequenceProcessor()

    with pytest.raises(ValueError, match="No sequences found"):
        processor.calculate_length([fasta])


def test_trim_and_filter(fasta_files, tmp_path):
    processor = SequenceProcessor()
    input_fasta = tmp_path / "input.fa"
    output_fasta = tmp_path / "output" / "trimmed.fa"

    input_fasta.write_text(
        ">valid1\nACGTAC\n"
        ">valid2\nTTTTGG\n"
        ">short\nACG\n"
        ">invalid\nACNTAC\n"
    )

    processor.trim_and_filter(input_fasta, output_fasta, X=4)

    records = list(SeqIO.parse(output_fasta, "fasta"))

    assert len(records) == 2
    assert [str(record.seq) for record in records] == [
        "ACGT",
        "TTTT",
    ]
    assert all(len(record.seq) == 4 for record in records)


def test_trim_and_filter_respects_max_sequences(tmp_path):
    input_fasta = tmp_path / "input.fa"
    output_fasta = tmp_path / "output.fa"

    records = [
        SeqRecord(Seq("ACGT"), id=f"seq{i}")
        for i in range(10)
    ]
    SeqIO.write(records, input_fasta, "fasta")

    processor = SequenceProcessor()
    processor.trim_and_filter(
        input_fasta, output_fasta, X=4, max_sequences=3
    )

    result = list(SeqIO.parse(output_fasta, "fasta"))

    assert len(result) == 3


def test_trim_and_filter_raises_for_missing_file(tmp_path):
    processor = SequenceProcessor()

    with pytest.raises(FileNotFoundError, match="FASTA file not found"):
        processor.trim_and_filter(
            tmp_path / "missing.fa",
            tmp_path / "output.fa",
            X=4,
        )


def test_verify_accepts_valid_sequences(tmp_path):
    fasta = tmp_path / "valid.fa"
    fasta.write_text(
        ">seq1\nACGT\n"
        ">seq2\nTTTT\n"
    )

    processor = SequenceProcessor()

    processor.verify(fasta, X=4)


def test_verify_raises_for_wrong_length(tmp_path):
    fasta = tmp_path / "invalid.fa"
    fasta.write_text(">seq1\nACG\n")

    processor = SequenceProcessor()

    with pytest.raises(ValueError, match="sequence length mismatch"):
        processor.verify(fasta, X=4)


def test_verify_raises_for_invalid_nucleotide(tmp_path):
    fasta = tmp_path / "invalid.fa"
    fasta.write_text(">seq1\nACNT\n")

    processor = SequenceProcessor()

    with pytest.raises(ValueError, match="invalid nucleotide"):
        processor.verify(fasta, X=4)


def test_verify_raises_for_missing_file(tmp_path):
    processor = SequenceProcessor()

    with pytest.raises(FileNotFoundError, match="FASTA file not found"):
        processor.verify(tmp_path / "missing.fa", X=4)


# -------------------- FASTA dataloader tests --------------------


def test_read_sequences(fasta_files):
    pos, _ = fasta_files

    result = read_sequences(pos)

    assert result == ["ACGT", "TGCA"]


def test_read_sequences_handles_multiline_and_lowercase_fasta(tmp_path):
    fasta = tmp_path / "sequences.fa"
    fasta.write_text(
        ">seq1\nacgt\nacgt\n"
        ">seq2\n ttgg \n"
    )

    result = read_sequences(fasta)

    assert result == ["ACGTACGT", "TTGG"]


def test_read_sequences_ignores_blank_lines(tmp_path):
    fasta = tmp_path / "sequences.fa"
    fasta.write_text(
        ">seq1\n\nACGT\n\n"
        ">seq2\n\nTTTT\n"
    )

    assert read_sequences(fasta) == ["ACGT", "TTTT"]


def test_read_sequences_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="FASTA file not found"):
        read_sequences(tmp_path / "missing.fa")


def test_create_labels_and_sequences(fasta_files):
    pos, neg = fasta_files

    sequences, labels = create_labels_and_sequences(pos, neg)

    assert sequences == ["ACGT", "TGCA", "AAAA", "CCCC"]
    assert labels == [1, 1, 0, 0]


def test_create_labels_and_sequences_without_negatives(fasta_files):
    pos, _ = fasta_files

    sequences, labels = create_labels_and_sequences(pos)

    assert sequences == ["ACGT", "TGCA"]
    assert labels == [1, 1]


# -------------------- SequenceDataset tests --------------------


def test_dataset_length(fasta_files):
    pos, neg = fasta_files

    dataset = SequenceDataset(pos, neg)

    assert len(dataset) == 4


def test_dataset_without_negative_sequences(fasta_files):
    pos, _ = fasta_files

    dataset = SequenceDataset(pos)

    assert len(dataset) == 2
    assert dataset.labels.tolist() == [1.0, 1.0]


def test_dataset_item_returns_tensor_and_label(fasta_files):
    pos, neg = fasta_files

    dataset = SequenceDataset(pos, neg)
    sequence, label = dataset[0]

    assert isinstance(sequence, torch.Tensor)
    assert isinstance(label, torch.Tensor)
    assert label.dtype == torch.float32
    assert label.item() == 1.0


def test_dataset_one_hot_encoding(fasta_files):
    pos, _ = fasta_files

    dataset = SequenceDataset(pos)
    sequence, _ = dataset[0]

    expected = torch.tensor(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=torch.float32,
    ).T

    assert torch.equal(sequence, expected)


def test_dataset_encoding_all_nucleotides(tmp_path):
    fasta = tmp_path / "sequences.fa"
    fasta.write_text(">seq1\nACGTN\n")

    dataset = SequenceDataset(fasta)
    sequence, _ = dataset[0]

    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
        ],
        dtype=torch.float32,
    )

    assert torch.equal(sequence, expected)


def test_dataset_unknown_nucleotide_uses_zero_encoding(tmp_path):
    fasta = tmp_path / "sequences.fa"
    fasta.write_text(">seq1\nAX\n")

    dataset = SequenceDataset(fasta)
    sequence, _ = dataset[0]

    assert torch.equal(
        sequence[:, 1],
        torch.zeros(4, dtype=torch.float32),
    )


def test_dataset_tensor_shape(fasta_files):
    pos, neg = fasta_files

    dataset = SequenceDataset(pos, neg)
    sequence, _ = dataset[0]

    assert sequence.shape == (4, 4)


def test_dataset_labels_match_sequence_classes(fasta_files):
    pos, neg = fasta_files

    dataset = SequenceDataset(pos, neg)

    assert dataset.labels.tolist() == [1.0, 1.0, 0.0, 0.0]


def test_dataset_sequences_are_float32(fasta_files):
    pos, neg = fasta_files

    dataset = SequenceDataset(pos, neg)
    sequence, _ = dataset[0]

    assert sequence.dtype == torch.float32


def test_process_multiple_lengths_creates_and_verifies_trimmed_files(tmp_path):
    from Bio import SeqIO
    from preprocessing.sequence_processor import SequenceProcessor

    fasta1 = tmp_path / "sequences1.fa"
    fasta2 = tmp_path / "sequences2.fa"

    fasta1.write_text(">seq1\nATCG\n")
    fasta2.write_text(">seq2\nATCGAT\n")

    processor = SequenceProcessor()
    processor.process_multiple_lengths([fasta1, fasta2])

    output1 = tmp_path / "sequences1_trimmed.fa"
    output2 = tmp_path / "sequences2_trimmed.fa"

    assert output1.exists()
    assert output2.exists()

    sequences1 = list(SeqIO.parse(str(output1), "fasta"))
    sequences2 = list(SeqIO.parse(str(output2), "fasta"))

    # Average length is 5, so the 4-base sequence is filtered out.
    assert len(sequences1) == 0

    # The 6-base sequence is trimmed to 5 bases.
    assert len(sequences2) == 1
    assert str(sequences2[0].seq) == "ATCGA"
    assert len(sequences2[0].seq) == 5
