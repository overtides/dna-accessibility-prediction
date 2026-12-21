import os
import random
from Bio import SeqIO
from Bio.Seq import Seq

# Generates negative genomic regions outside the positive intervals and extracts the corresponding DNA sequences as FASTA
class NegativeGenerator:
    def __init__(self, genome, genome_file):
        # Path to reference genome FASTA file
        self.genome = genome

        # Genome size file that contains chromosome name and length, for bedtools
        self.genome_file = genome_file

    # Generates the negative genomic regions with sliding windows
    # Note: the negative regions are sampled from genomic regions outside of the positive regions (defined in clean_bed) 
    def generate_sliding_windows(self, clean_bed, X, max_negatives=6250):
        # Temporary BED file to store genomic regions outside of positive intervals
        temp_neg = "temp_neg.bed"

        # Final BED file that contains the fixed-length negative window
        neg_windows = clean_bed.replace("_clean.bed", "_neg_windows.bed")

        # Uses bedtools to find regions of the genome that are inaccessible 
        os.system(f"bedtools complement -i {clean_bed} -g {self.genome_file} > {temp_neg}")

        windows = []

        # Iterates through each negative region from the complement file
        with open(temp_neg) as f:
            for line in f:
                chr, start, end = line.strip().split()[:3]

                start = int(start)
                end = int(end)

                # Only process regions that are large enough to contain a window of length X
                if end - start >= X:
                    # Generates sliding windows of length X across the calculated region
                    for s in range(start, end - X + 1, X):
                        windows.append((chr, s, s + X))

        # Limits number of negative samples to 5,000 per file
        if max_negatives and len(windows) > max_negatives:
            windows = random.sample(windows, max_negatives)

        # Writes a BED file containing the generated negative windows
        with open(neg_windows, "w") as out:
            for chr, s, e in windows:
                out.write(f"{chr}\t{s}\t{e}\n")

        return neg_windows
    
    # Extracts DNA sequence from genome by using BED coordinates
    # Coverts genomic regions into FASTA sequences
    def extract_sequences(self, bed_file, output_fasta, genome_fasta):
        # genome_fasta is the path to the reference genome FASTA
        cmd = f"bedtools getfasta -fi {genome_fasta} -bed {bed_file} -fo {output_fasta}"
        # Prints command (debugging)
        print("Running:", cmd)
        # Executes bedtools command
        os.system(cmd)

        # Converts all sequences to uppercase
        records = []
        for record in SeqIO.parse(output_fasta, "fasta"):
            record.seq = Seq(str(record.seq).upper())
            records.append(record)

        # Saves uppercased nucleotides to file
        SeqIO.write(records, output_fasta, "fasta")
    