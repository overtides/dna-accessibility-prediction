# genomic_preprocessor.py
# Genomic preprocessing: genome setup, BED cleaning, negative-region generation, and FASTA sequence extraction.

import random
import subprocess

from Bio import SeqIO
from Bio.Seq import Seq

from paths import REFERENCE_GENOME, resolve_path


class GenomicPreprocessor:
    VALID_CHR = []

    for i in range(1, 23):
        VALID_CHR.append(f"chr{i}")

    VALID_CHR.append("chrX")
    VALID_CHR.append("chrY")

    def __init__(self, genome_path=REFERENCE_GENOME):
        self.genome = resolve_path(genome_path)
        self.genome_file = self.genome.with_suffix(".genome")

    @staticmethod
    def _require_file(path, label):
        path = resolve_path(path)

        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

        return path

    # - - - - - - - - - - - - - - - - reference genome - - - - - - - - - - - - - - - - -
    def setup(self):
        self._require_file(self.genome, "Reference genome")

        self.genome_file.parent.mkdir(parents=True, exist_ok=True)

        with self.genome_file.open("w") as out:
            for record in SeqIO.parse(str(self.genome), "fasta"):
                out.write(f"{record.id}\t{len(record.seq)}\n")

    # - - - - - - - - - - - - - - - - bed cleaning - - - - - - - - - - - - - - - - - - -
    def clean_bed(self, bed_file):
        bed_file = self._require_file(bed_file, "BED file")

        clean_bed = bed_file.with_name(f"{bed_file.stem}_clean.bed")
        regex = "^(" + "|".join(self.VALID_CHR) + ")"

        cmd = {
            f"awk '$3>$2' '{bed_file}' | "
            f"awk -v pattern='{regex}' '$1 ~ pattern' | "
            "bedtools sort -i - | "
            f"bedtools merge -i - > '{clean_bed}'"
        }

        subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")

        return clean_bed

    # - - - - - - - - - - - - - - - - negative regions - - - - - - - - - - - - - - - - -
    def generate_sliding_windows(self, clean_bed, X, max_negatives=6250):
        self._require_file(self.genome_file, "Genome file")
        clean_bed = self._require_file(clean_bed, "BED file")

        # Store temp and final BED files alongside the input BED file
        temp_neg = clean_bed.with_name(f"{clean_bed.stem}_temp_neg.bed")
        neg_windows = clean_bed.with_name(clean_bed.name.replace("_clean.bed", "_neg_windows.bed"))

        with temp_neg.open("w") as out:
            subprocess.run(
                [
                    "bedtools", "complement",
                    "-i", str(clean_bed),
                    "-g", str(self.genome_file),
                ],
                stdout=out, check=True)

        windows = []

        with temp_neg.open() as f:
            for line in f:
                chrom, start, end = line.strip().split()[:3]

                start = int(start)
                end = int(end)

                # Only process regions large enough to contain a window of length X
                if end - start >= X:
                    for s in range(start, end - X + 1, X):
                        windows.append((chrom, s, s + X))

        # Randomly subsample windows when the number exceeds the limit.
        if max_negatives and len(windows) > max_negatives:
            windows = random.sample(windows, max_negatives)

        with neg_windows.open("w") as out:
            for chrom, start, end in windows:
                out.write(f"{chrom}\t{start}\t{end}\n")

        return neg_windows

    # - - - - - - - - - - - - - - - - sequence extraction - - - - - - - - - - - - - -
    # Write the uppercased sequence of each BED interval to output_fasta.
    def extract_sequences(self, bed_file, output_fasta, genome_fasta=None):
        bed_file = resolve_path(bed_file)
        output_fasta = resolve_path(output_fasta)

        if genome_fasta is None:
            genome_fasta = self.genome

        bed_file = self._require_file(bed_file, "BED file")
        genome_fasta = self._require_file(genome_fasta, "Reference genome")

        output_fasta.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "bedtools", "getfasta",
            "-fi", str(genome_fasta),
            "-bed", str(bed_file),
            "-fo", str(output_fasta),
        ]

        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

        records = []
        for record in SeqIO.parse(str(output_fasta), "fasta"):
            record.seq = Seq(str(record.seq).upper())
            records.append(record)

        SeqIO.write(records, str(output_fasta), "fasta")