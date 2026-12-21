# negative_generator.py
# Generate negative genomic regions and extract their DNA sequences.

import random
import subprocess

from Bio import SeqIO
from Bio.Seq import Seq

from paths import resolve_path


class NegativeGenerator:
    def __init__(self, genome_file):
        self.genome_file = resolve_path(genome_file)

    def generate_sliding_windows(self, clean_bed, X, max_negatives=6250):
        if not self.genome_file.is_file():
            raise FileNotFoundError( f"Genome file not found: {self.genome_file}")
        
        clean_bed = resolve_path(clean_bed)

        if not clean_bed.is_file():
            raise FileNotFoundError(f"BED file not found: {clean_bed}")

        # Store temporary and final BED files alongside the input BED file.
        temp_neg = clean_bed.with_name(f"{clean_bed.stem}_temp_neg.bed")
        neg_windows = clean_bed.with_name(clean_bed.name.replace("_clean.bed", "_neg_windows.bed"))


        with temp_neg.open("w") as out:
            subprocess.run(
                [
                    "bedtools", "complement",
                    "-i", str(clean_bed),
                    "-g", str(self.genome_file)
                ], stdout=out, check=True)

        windows = []

        with temp_neg.open() as f:
            for line in f:
                chrom, start, end = line.strip().split()[:3]

                start = int(start)
                end = int(end)

                # Only process regions that are large enough to contain a window of length X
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
    
    def extract_sequences(self, bed_file, output_fasta, genome_fasta):
        bed_file = resolve_path(bed_file)
        output_fasta = resolve_path(output_fasta)
        genome_fasta = resolve_path(genome_fasta)

        if not bed_file.is_file():
            raise FileNotFoundError(f"BED file not found: {bed_file}")

        if not genome_fasta.is_file():
            raise FileNotFoundError(f"Reference genome not found: {genome_fasta}")

        output_fasta.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "bedtools", "getfasta",
            "-fi", str(genome_fasta),
            "-bed", str(bed_file),
            "-fo", str(output_fasta)
        ]

        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

        records = []
        for record in SeqIO.parse(str(output_fasta), "fasta"):
            record.seq = Seq(str(record.seq).upper())
            records.append(record)

        SeqIO.write(records, str(output_fasta), "fasta")
    