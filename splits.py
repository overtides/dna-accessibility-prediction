# splits.py
# Chromosome-based dataset splitting to prevent genomic data leakage between train/val/test.

from Bio import SeqIO
from torch.utils.data import Subset

from paths import resolve_path


def get_chromosomes(fasta_file):
    # bedtools getfasta headers look like "chr1:100-200"
    fasta_file = resolve_path(fasta_file)
    chromosomes = []

    for record in SeqIO.parse(str(fasta_file), "fasta"):
        chromosomes.append(record.id.split(":")[0])

    return chromosomes


def split_by_chromosome(dataset, chroms, val_chroms, test_chroms):
    train_indices = []
    val_indices = []
    test_indices = []

    for i, chrom in enumerate(chroms):
        if chrom in test_chroms:
            test_indices.append(i)

        elif chrom in val_chroms:
            val_indices.append(i)

        else:
            train_indices.append(i)

    return Subset(dataset, train_indices), Subset(dataset, val_indices), Subset(dataset, test_indices)


def check_no_chromosome_overlap(chroms, train_dataset, val_dataset, test_dataset):
    train_chroms = set()
    for i in train_dataset.indices:
        train_chroms.add(chroms[i])

    val_chroms = set()
    for i in val_dataset.indices:
        val_chroms.add(chroms[i])

    test_chroms = set()
    for i in test_dataset.indices:
        test_chroms.add(chroms[i])
        
    if train_chroms & val_chroms:
        raise ValueError(f"Train/val chromosome overlap: {sorted(train_chroms & val_chroms)}")

    if train_chroms & test_chroms:
        raise ValueError(f"Train/test chromosome overlap: {sorted(train_chroms & test_chroms)}")

    if val_chroms & test_chroms:
        raise ValueError(f"Val/test chromosome overlap: {sorted(val_chroms & test_chroms)}")