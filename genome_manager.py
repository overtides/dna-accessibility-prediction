from Bio import SeqIO
import os

# Handles reference genome setup for BED and sequence processing
class GenomeManager:
    def __init__(self, genome_path="reference/hg38.fa"):
        # File path for the reference genome file
        self.genome = genome_path

        # Path to the genome size file, needed by bedtools
        self.genome_file = genome_path.replace(".fa", ".genome")

    # Ensures that the reference genome file exists before file is processed
    def setup(self):
        # Genome path file does not exist
        if not os.path.isfile(self.genome):
            raise FileNotFoundError(self.genome)
        
        # Creates genome size file, which lists the chromosome names and lengths
        with open(self.genome_file,"w") as out:
            # Iterates through the FASTA file by each sequence
            for record in SeqIO.parse(self.genome, "fasta"):
                # Writes the chromosome name and sequence length
                out.write(f"{record.id}\t{len(record.seq)}\n")