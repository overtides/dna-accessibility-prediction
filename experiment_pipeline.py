import os

from bed_processor import BedProcessor
from sequence_processor import SequenceProcessor
from negative_generator import NegativeGenerator

# Creates the experiment workflow to predict the accessible regions of DNA
class ExperimentPipeline:
    def __init__(self, genome, genome_file, reference_fastas):
        # Path to reference genome FASTA file
        self.genome = genome

        # Genome size file, for bedtools
        self.genome_file = genome_file

        # Handles BED cleaning and merging
        self.bed = BedProcessor()

        # Handles sequence trimming and validation
        self.seq = SequenceProcessor()

        # Generates negative sequences
        self.neg = NegativeGenerator(genome, genome_file)

        # Computes the global trimming length X from fasta files
        self.X = self.seq.calculate_length(reference_fastas)

    # Runs experiment pipeline for a BED file
    def run(self, bed_file, exp_id, raw_fasta):
        print(f"\n--------- Experiment #{exp_id} ---------")

        # Clean BED file (sort, merge, and filter valid chromosomes)
        clean_bed = self.bed.clean_bed(bed_file)
        
        # Trim positive sequences to global length X
        pos_fasta = f"exp{exp_id}_pos.fa"
        self.seq.trim_and_filter(raw_fasta, pos_fasta, self.X, max_sequences=6250)

        # Verifies number of positive sequences
        self.seq.verify(pos_fasta, self.X)

        # Generate negative BED windows of length X & limits number of negatives to match the positives
        neg_bed = self.neg.generate_sliding_windows(clean_bed, self.X, max_negatives=6250)

        # Extracts negative sequences from genome
        neg_fasta = f"exp{exp_id}_neg.fa"
        # self.genome here must be the string path
        self.neg.extract_sequences(neg_bed, neg_fasta, genome_fasta=self.genome)        
        
        print(f"Experiment {exp_id} complete.")        
        return self.X

    def cross_tissue_run(self, train_bed, train_fasta, test_fasta, exp_id):
        print(f"\n--------- Cross-Tissue Experiment [#5] ---------")

        # Clean training BED
        clean_bed = self.bed.clean_bed(train_bed)

        # Trim positive sequences from training tissue
        pos_fasta = f"exp{exp_id}_pos.fa"
        self.seq.trim_and_filter(train_fasta, pos_fasta, self.X, max_sequences=6250)
        self.seq.verify(pos_fasta, self.X)

        # Generate negatives from the training tissue BED
        neg_bed = self.neg.generate_sliding_windows(clean_bed, self.X, max_negatives=6250)
        neg_fasta = f"exp{exp_id}_neg.fa"
        self.neg.extract_sequences(neg_bed, neg_fasta, genome_fasta=self.genome)

        # Test tissue: just trim to X (no negative generation needed)
        test_pos = f"exp{exp_id}_test_pos.fa"
        self.seq.trim_and_filter(test_fasta, test_pos, self.X, max_sequences=6250)
        self.seq.verify(test_pos, self.X)

        print("Experiment 5 complete.")
        return pos_fasta, neg_fasta, test_pos