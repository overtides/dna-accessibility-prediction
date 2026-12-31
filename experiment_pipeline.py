# experiment_pipeline.py
# Coordinates the genomic preprocessing workflow for individual and cross-cell-type DNA accessibility experiments.

from preprocessing.sequence_processor import SequenceProcessor

from paths import resolve_path


class ExperimentPipeline:
    def __init__(self, preprocessor, reference_fastas, pre_cfg):
        self.pre = preprocessor
        self.cfg = pre_cfg
        self.seq = SequenceProcessor()

        self.X = self.seq.calculate_length(reference_fastas)

    def run(self, bed_file, exp_id, raw_fasta):
        print(f"\n--------- Experiment #{exp_id} ---------")

        clean_bed = self.pre.clean_bed(bed_file)
        
        # Store experiment outputs in the project runs directory.
        pos_fasta = resolve_path(f"runs/exp{exp_id}_pos.fa")
        self.seq.trim_and_filter(raw_fasta, pos_fasta, self.X, max_sequences=self.cfg.max_positives)
        self.seq.verify(pos_fasta, self.X)

        neg_bed = self.pre.generate_sliding_windows(clean_bed, self.X, max_negatives=self.cfg.max_negatives)
        neg_raw = resolve_path(f"runs/exp{exp_id}_neg_raw.fa")
        self.pre.extract_sequences(neg_bed, neg_raw)

        neg_fasta = resolve_path(f"runs/exp{exp_id}_neg.fa")
        self.seq.trim_and_filter(neg_raw, neg_fasta, self.X, max_sequences=self.cfg.max_negatives)

        print(f"Experiment {exp_id} complete.")        
        return self.X

    def cross_cell_type_run(self, train_bed, train_fasta, test_fasta, exp_id):
        print(f"\n--------- Cross-Cell-Type Experiment {exp_id} ---------")

        clean_bed = self.pre.clean_bed(train_bed)
        pos_fasta = resolve_path(f"runs/exp{exp_id}_pos.fa")
        self.seq.trim_and_filter(train_fasta, pos_fasta, self.X, max_sequences=self.cfg.max_positives)
        self.seq.verify(pos_fasta, self.X)

        neg_bed = self.pre.generate_sliding_windows(clean_bed, self.X, max_negatives=self.cfg.max_negatives)
        neg_raw = resolve_path(f"runs/exp{exp_id}_neg_raw.fa")
        self.pre.extract_sequences(neg_bed, neg_raw)

        neg_fasta = resolve_path(f"runs/exp{exp_id}_neg.fa")
        self.seq.trim_and_filter(neg_raw, neg_fasta, self.X, max_sequences=self.cfg.max_negatives)
        
        test_pos = resolve_path(f"runs/exp{exp_id}_test_pos.fa")
        self.seq.trim_and_filter(test_fasta, test_pos, self.X, max_sequences=self.cfg.max_positives)
        self.seq.verify(test_pos, self.X)

        print(f"Experiment {exp_id} complete.")
        return pos_fasta, neg_fasta, test_pos