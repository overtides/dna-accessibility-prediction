import pytest
from torch.utils.data import Subset

from splits import split_by_chromosome, check_no_chromosome_overlap


def make_split():
    dataset = list(range(6))
    chroms = ["chr1", "chr1", "chr8", "chr8", "chr11", "chr2"]
    return dataset, chroms


def test_split_by_chromosome_assigns_held_out_chromosomes():
    dataset, chroms = make_split()

    train, val, test = split_by_chromosome(dataset, chroms, {"chr11"}, {"chr8"})

    assert train.indices == [0, 1, 5]
    assert val.indices == [4]
    assert test.indices == [2, 3]


def test_check_no_chromosome_overlap_passes_for_valid_split():
    dataset, chroms = make_split()
    train, val, test = split_by_chromosome(dataset, chroms, {"chr11"}, {"chr8"})

    check_no_chromosome_overlap(chroms, train, val, test)


def test_check_no_chromosome_overlap_raises_on_shared_chromosome():
    dataset, chroms = make_split()
    train = Subset(dataset, [0, 1])
    val = Subset(dataset, [1, 4])  # index 1 is chr1, which is also in train
    test = Subset(dataset, [2, 3])

    with pytest.raises(ValueError, match="Train/val chromosome overlap"):
        check_no_chromosome_overlap(chroms, train, val, test)