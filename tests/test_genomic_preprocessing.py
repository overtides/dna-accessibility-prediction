
# test_genomic_preprocessing.py
# Tests for genomic preprocessing: genome setup, BED cleaning, negative-region generation, and FASTA sequence extraction.

import random

import pytest
from Bio import SeqIO

from preprocessing.genomic_preprocessor import GenomicPreprocessor


@pytest.fixture
def genome_files(tmp_path):
    genome = tmp_path / "test.fa"
    genome.write_text(
        ">chr1\n"
        "ACGTACGTACGT\n"
        ">chr2\n"
        "TTTTCCCCAAAA\n"
        ">chrM\n"
        "GGGGGGGGGGGG\n"
    )

    preprocessor = GenomicPreprocessor(genome)
    return preprocessor, genome


def test_require_file_returns_existing_path(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("test")

    result = GenomicPreprocessor._require_file(path, "Input")

    assert result == path


def test_require_file_raises_for_missing_file(tmp_path):
    path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError, match="Input not found"):
        GenomicPreprocessor._require_file(path, "Input")


def test_setup_creates_genome_file(genome_files):
    preprocessor, _ = genome_files
    preprocessor.setup()

    assert preprocessor.genome_file.exists()
    assert preprocessor.genome_file.read_text() == (
        "chr1\t12\n"
        "chr2\t12\n"
        "chrM\t12\n"
    )


def test_setup_raises_when_reference_genome_missing(tmp_path):
    preprocessor = GenomicPreprocessor(tmp_path / "missing.fa")

    with pytest.raises(FileNotFoundError, match="Reference genome not found"):
        preprocessor.setup()


def test_clean_bed_filters_sorts_and_merges(tmp_path):
    bed = tmp_path / "input.bed"
    bed.write_text(
        "chr2\t5\t10\n"
        "chr1\t8\t12\n"
        "chr1\t0\t5\n"
        "chr1\t4\t9\n"
        "chr1\t10\t10\n"
        "chr1\t12\t8\n"
        "chrM\t0\t5\n"
        "chrUn\t0\t5\n"
    )

    preprocessor = GenomicPreprocessor(tmp_path / "genome.fa")

    result = preprocessor.clean_bed(bed)

    assert result == tmp_path / "input_clean.bed"
    assert result.exists()
    assert result.read_text() == (
        "chr1\t0\t12\n"
        "chr2\t5\t10\n"
    )


def test_clean_bed_raises_when_input_missing(tmp_path):
    preprocessor = GenomicPreprocessor(tmp_path / "genome.fa")

    with pytest.raises(FileNotFoundError, match="BED file not found"):
        preprocessor.clean_bed(tmp_path / "missing.bed")


# -------------------- negative sequence region tests --------------------

def test_generate_sliding_windows(genome_files, tmp_path):
    preprocessor, _ = genome_files
    preprocessor.setup()

    clean_bed = tmp_path / "regions_clean.bed"
    clean_bed.write_text(
        "chr1\t0\t4\n"
        "chr2\t4\t8\n"
    )

    result = preprocessor.generate_sliding_windows(clean_bed, X=2, max_negatives=None)

    assert result.exists()
    assert result == tmp_path / "regions_neg_windows.bed"

    assert result.read_text().splitlines() == [
        "chr1\t4\t6",
        "chr1\t6\t8",
        "chr1\t8\t10",
        "chr1\t10\t12",
        "chr2\t0\t2",
        "chr2\t2\t4",
        "chr2\t8\t10",
        "chr2\t10\t12",
        "chrM\t0\t2",
        "chrM\t2\t4",
        "chrM\t4\t6",
        "chrM\t6\t8",
        "chrM\t8\t10",
        "chrM\t10\t12",
    ]


def test_generate_sliding_windows_ignores_short_regions(genome_files, tmp_path):
    preprocessor, _ = genome_files
    preprocessor.setup()

    clean_bed = tmp_path / "regions_clean.bed"
    clean_bed.write_text(
        "chr1\t0\t10\n"
        "chr2\t0\t2\n"
        "chrM\t0\t2\n"
    )

    result = preprocessor.generate_sliding_windows(clean_bed, X=5, max_negatives=None)

    assert result.read_text().splitlines() == [
        "chr2\t2\t7",
        "chr2\t7\t12",
        "chrM\t2\t7",
        "chrM\t7\t12",
    ]


def test_generate_sliding_windows_respects_max_negatives(genome_files, tmp_path):
    preprocessor, _ = genome_files
    preprocessor.setup()

    clean_bed = tmp_path / "regions_clean.bed"
    clean_bed.write_text("chr1\t0\t2\n")

    result = preprocessor.generate_sliding_windows(clean_bed, X=1, max_negatives=3)

    assert len(result.read_text().splitlines()) == 3


def test_generate_sliding_windows_is_reproducible(genome_files, tmp_path):
    preprocessor, _ = genome_files
    preprocessor.setup()

    clean_bed = tmp_path / "regions_clean.bed"
    clean_bed.write_text("chr1\t0\t2\n")

    random.seed(42)
    first = preprocessor.generate_sliding_windows(clean_bed, X=1, max_negatives=2).read_text()

    random.seed(42)
    second = preprocessor.generate_sliding_windows(clean_bed, X=1, max_negatives=2).read_text()

    assert first == second


def test_generate_sliding_windows_requires_genome_file(tmp_path, genome_files):
    preprocessor, _ = genome_files

    with pytest.raises(FileNotFoundError, match="Genome file not found"):
        preprocessor.generate_sliding_windows(tmp_path / "regions_clean.bed", X=2)


def test_generate_sliding_windows_requires_bed_file(genome_files, tmp_path):
    preprocessor, _ = genome_files
    preprocessor.setup()

    with pytest.raises(FileNotFoundError, match="BED file not found"):
        preprocessor.generate_sliding_windows(tmp_path / "missing.bed", X=2)


def test_negative_windows_stay_within_chromosome_boundaries(genome_files, tmp_path):
    preprocessor, _ = genome_files
    preprocessor.setup()

    clean_bed = tmp_path / "regions_clean.bed"
    clean_bed.write_text(
        "chr1\t0\t3\n"
        "chr2\t9\t12\n"
    )

    window_length = 5

    result = preprocessor.generate_sliding_windows(clean_bed, X=window_length, max_negatives=None)

    for line in result.read_text().splitlines():
        chrom, start, end = line.split()
        start = int(start)
        end = int(end)

        assert chrom in {"chr1", "chr2", "chrM"}
        assert start >= 0
        assert end <= 12
        assert end - start == window_length


def test_negative_windows_do_not_overlap_positive_regions(genome_files, tmp_path):
    preprocessor, _ = genome_files
    preprocessor.setup()

    positive_regions = [
        ("chr1", 4, 8),
        ("chr2", 2, 6),
    ]

    clean_bed = tmp_path / "regions_clean.bed"
    clean_bed.write_text(
        "chr1\t4\t8\n"
        "chr2\t2\t6\n"
    )

    result = preprocessor.generate_sliding_windows(clean_bed, X=2, max_negatives=None)

    for line in result.read_text().splitlines():
        chrom, start, end = line.split()
        start = int(start)
        end = int(end)

        for positive_chrom, positive_start, positive_end in positive_regions:
            if chrom == positive_chrom:
                assert (
                    end <= positive_start or start >= positive_end
                ), f"Negative window overlaps positive region: {line}"


def test_negative_windows_all_have_requested_length(genome_files, tmp_path):
    preprocessor, _ = genome_files
    preprocessor.setup()

    clean_bed = tmp_path / "regions_clean.bed"
    clean_bed.write_text(
        "chr1\t2\t4\n"
        "chr2\t5\t8\n"
    )

    window_length = 3

    result = preprocessor.generate_sliding_windows(clean_bed, X=window_length, max_negatives=None)

    windows = result.read_text().splitlines()

    assert windows

    for line in windows:
        _, start, end = line.split()
        assert int(end) - int(start) == window_length


def test_generate_sliding_windows_returns_empty_file_when_no_region_is_large_enough(genome_files, tmp_path):
    preprocessor, _ = genome_files
    preprocessor.setup()

    clean_bed = tmp_path / "regions_clean.bed"
    clean_bed.write_text(
        "chr1\t0\t8\n"
        "chr2\t0\t12\n"
        "chrM\t0\t12\n"
    )

    result = preprocessor.generate_sliding_windows(clean_bed, X=5, max_negatives=None)

    assert result.exists()
    assert result.read_text() == ""


# -------------------- fasta sequence extraction tests --------------------
def test_extract_sequences(genome_files, tmp_path):
    preprocessor, _ = genome_files

    bed = tmp_path / "regions.bed"
    bed.write_text(
        "chr1\t0\t4\n"
        "chr2\t4\t8\n"
    )

    output = tmp_path / "output" / "sequences.fa"

    preprocessor.extract_sequences(bed, output)

    assert output.exists()

    records = list(SeqIO.parse(output, "fasta"))

    assert len(records) == 2
    assert str(records[0].seq) == "ACGT"
    assert str(records[1].seq) == "CCCC"
    assert all(
        str(record.seq) == str(record.seq).upper()
        for record in records
    )


def test_extract_sequences_uses_custom_genome(genome_files, tmp_path):
    preprocessor, _ = genome_files

    custom_genome = tmp_path / "custom.fa"
    custom_genome.write_text(">chr1\nAAAACCCCGGGG\n")

    bed = tmp_path / "regions.bed"
    bed.write_text("chr1\t0\t4\n")

    output = tmp_path / "custom_output.fa"

    preprocessor.extract_sequences(bed, output, genome_fasta=custom_genome)

    records = list(SeqIO.parse(output, "fasta"))

    assert len(records) == 1
    assert str(records[0].seq) == "AAAA"


def test_extract_sequences_raises_when_bed_missing(genome_files, tmp_path):
    preprocessor, _ = genome_files

    with pytest.raises(FileNotFoundError, match="BED file not found"):
        preprocessor.extract_sequences(tmp_path / "missing.bed", tmp_path / "output.fa")


def test_extract_sequences_raises_when_genome_missing(genome_files, tmp_path):
    preprocessor, _ = genome_files

    bed = tmp_path / "regions.bed"
    bed.write_text("chr1\t0\t4\n")

    with pytest.raises(FileNotFoundError, match="Reference genome not found"):
        preprocessor.extract_sequences(bed, tmp_path / "output.fa", genome_fasta=tmp_path / "missing.fa")