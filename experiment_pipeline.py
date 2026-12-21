# experiment_pipeline.py
# Coordinates the genomic preprocessing workflow for individual and cross-tissue DNA accessibility experiments.

from preprocessing.bed_processor import BedProcessor
from preprocessing.sequence_processor import SequenceProcessor
from preprocessing.negative_generator import NegativeGenerator

from paths import resolve_path


class ExperimentPipeline:
    def __init__(self, genome, genome_file, reference_fastas):
        self.genome = resolve_path(genome)
        self.genome_file = resolve_path(genome_file)

        self.bed = BedProcessor()
        self.seq = SequenceProcessor()
        self.neg = NegativeGenerator(self.genome_file)

        self.X = self.seq.calculate_length(reference_fastas)

    def run(self, bed_file, exp_id, raw_fasta):
        print(f"\n--------- Experiment #{exp_id} ---------")

        clean_bed = self.bed.clean_bed(bed_file)
        
        # Store experiment outputs in the project runs directory.
        pos_fasta = resolve_path(f"runs/exp{exp_id}_pos.fa")
        self.seq.trim_and_filter(raw_fasta, pos_fasta, self.X, max_sequences=6250)
        self.seq.verify(pos_fasta, self.X)

        neg_bed = self.neg.generate_sliding_windows(clean_bed, self.X, max_negatives=6250)
        neg_fasta = resolve_path(f"runs/exp{exp_id}_neg.fa")
        self.neg.extract_sequences(neg_bed, neg_fasta, genome_fasta=self.genome)        
        
        print(f"Experiment {exp_id} complete.")        
        return self.X

    def cross_tissue_run(self, train_bed, train_fasta, test_fasta, exp_id):
        print(f"\n--------- Cross-Tissue Experiment [#5] ---------")

        clean_bed = self.bed.clean_bed(train_bed)
        pos_fasta = resolve_path(f"runs/exp{exp_id}_pos.fa")
        self.seq.trim_and_filter(train_fasta, pos_fasta, self.X, max_sequences=6250)
        self.seq.verify(pos_fasta, self.X)

        neg_bed = self.neg.generate_sliding_windows(clean_bed, self.X, max_negatives=6250)
        neg_fasta = resolve_path(f"runs/exp{exp_id}_neg.fa")
        self.neg.extract_sequences(neg_bed, neg_fasta, genome_fasta=self.genome)

        test_pos = resolve_path(f"runs/exp{exp_id}_test_pos.fa")
        self.seq.trim_and_filter(test_fasta, test_pos, self.X, max_sequences=6250)
        self.seq.verify(test_pos, self.X)

        print("Experiment 5 complete.")
        return pos_fasta, neg_fasta, test_pos