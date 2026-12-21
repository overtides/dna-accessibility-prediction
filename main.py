import os
import random
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import random_split, DataLoader
from Bio import SeqIO
from Bio.Seq import Seq

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from negative_generator import NegativeGenerator
from genome_manager import GenomeManager
from experiment_pipeline import ExperimentPipeline
from dataset import SequenceDataset
from model import Net
from train import Train

# Uses CPU version of PyTorch by default
device = torch.device("cpu")

# Extracts sequences from BED to FASTA file via bedtools
def get_sequences_from_bed(fasta_file, bed_file, out_fasta):
    cmd = f"bedtools getfasta -fi {fasta_file} -bed {bed_file} -fo {out_fasta}"
    ret = os.system(cmd)
    if ret != 0:
        # Failed to extract sequences
        raise RuntimeError(f"bedtools getfasta failed on {bed_file}")
    print(f"FASTA saved: {out_fasta}")

# Combines and sample sequences across all experiments
def create_final_dataset(exp_count=4, pos_total=25000, neg_total=25000):
    # Collects positive and negative sequences from all experiments
    final_pos = []
    final_neg = []

    # Load sequences from each experiment
    for i in range(1, exp_count + 1):
        # Load positive sequences
        pos_fasta = f"exp{i}_pos.fa"
        pos_seqs = list(SeqIO.parse(pos_fasta, "fasta"))
        final_pos.extend(pos_seqs)

        # Load negative sequences
        neg_fasta = f"exp{i}_neg.fa"
        neg_seqs = list(SeqIO.parse(neg_fasta, "fasta"))
        final_neg.extend(neg_seqs)

    # Random sampling to get exact total sequences
    if len(final_pos) > pos_total:
        final_pos = random.sample(final_pos, pos_total)
    if len(final_neg) > neg_total:
        final_neg = random.sample(final_neg, neg_total)

    # Save final datasets
    SeqIO.write(final_pos, "final_pos.fa", "fasta")
    SeqIO.write(final_neg, "final_neg.fa", "fasta")
    print(f"Final positive sequences: {len(final_pos)}")
    print(f"Final negative sequences: {len(final_neg)}")

# Pad or trim sequences to a fixed length X
def pad_or_trim_fasta_biopython(input_fasta, output_fasta, X):
    # List to store preprocessed record objects
    new_records = []

    # Parse sequences from input FASTA file
    for record in SeqIO.parse(input_fasta, "fasta"):
        # Converts sequence to uppercase
        seq = str(record.seq).upper()
        # Sequences shorter than X
        if len(seq) < X:
            # Pads shorter sequences, using "N" as unknown
            seq += "N" * (X - len(seq))
        # Sequences longer than X
        else:
            # Truncates longer sequences to equal X
            seq = seq[:X]

        # Replaces original record sequence with the modified one
        record.seq = Seq(seq)

        # Adds sequence record to list
        new_records.append(record)

    # Writes processed sequences to output FASTA file
    SeqIO.write(new_records, output_fasta, "fasta")

    # Debugging
    print(f"Padded/truncated {len(new_records)} sequences to length {X}: {output_fasta}")

def balance_dataset(dataset, neg_count):
    # Track positive and negative labels
    pos_indices = []
    neg_indices = []

    # Only care about label
    for i, (_, label) in enumerate(dataset):
        if label == 1:
            # Add to positive
            pos_indices.append(i)

        else:
            # Add to negative
            neg_indices.append(i)

    # Randomly sample fixed number of and negative samples
    pos_indices = random.sample(pos_indices, min(len(pos_indices), neg_count))
    neg_indices = random.sample(neg_indices, min(len(neg_indices), neg_count))

    # Combine positives and negatives
    balanced_indices = pos_indices + neg_indices

    # Shuffle classes
    random.shuffle(balanced_indices)

    # Return subset from original dataset using the shuffled classes
    return torch.utils.data.Subset(dataset, balanced_indices)


def main():
    # Step 1: prepare BED files and reference genomes

    # Defines BED files for experiments 1-4, containing coordinates of genomic regions (the peaks) 
    # that will be treated as positive sequences
    beds = [
        "ENCFF742CTJ.bed",
        "ENCFF351SNL.bed",
        "ENCFF990FZY.bed",
        "ENCFF678EOZ.bed"
    ]

    # Load hg38 reference genome
    genome = GenomeManager("reference/hg38.fa")
    # Ensures genome index/lengths are available
    genome.setup()
    # Path to FASTA file
    genome_file = genome.genome_file

    clipped_beds = []
    raw_fastas = []

    # Step 2: clip BED files to chromosome boundaries and generate FASTA
    for bed in beds:
        # Clips BED coordinates to prevent any out-of-bound errors
        clipped_bed = bed.replace(".bed", "_clipped.bed")
        clipped_beds.append(clipped_bed)

        # Adjusts any coordinates exceeding chromosome lengths using awk
        cmd = (
            f"awk 'NR==FNR{{len[$1]=$2; next}} "
            f"$3>len[$1]{{$3=len[$1]}} $2<len[$1]' {genome_file} {bed} > {clipped_bed}"
        )
        os.system(cmd)
        print(f"Clipped BED saved: {clipped_bed}")

        # Generates raw FASTA sequences using bedtools
        raw_fasta = bed.replace(".bed", "_raw.fa")
        raw_fastas.append(raw_fasta)
        get_sequences_from_bed("reference/hg38.fa", clipped_bed, raw_fasta)

    # Step 3: run experiments 1-4 using ExperimentPipeline
    pipeline = ExperimentPipeline(genome.genome, genome_file, raw_fastas)


    # Iterates through each experiment
    for i in range(4):
        clipped_bed = clipped_beds[i]
        raw_fasta = raw_fastas[i]

        # Pipeline determines sequence trimming and padding length for X to stay consistent
        X = pipeline.run(clipped_bed, i+1, raw_fasta)
        print(f"Experiment {i+1} used trimming length X = {X}")

    # Step 4: create final dataset, with ~25k positive / 25k negative sequences
    # It aggregates sequences from all 4 experiments to produce ~50k total sequences
    create_final_dataset()

    # Step 5: cross-tissue generalization (Exp5)
    # Blood (ENCFF838MJD) is used to train, body fluid (ENCFF478ZBE) is used to test
    exp5_beds = ["ENCFF838MJD.bed", "ENCFF478ZBE.bed"]
    exp5_clipped = []
    exp5_fastas = []

    # Clips BED files to genome and generates raw FASTA
    for bed in exp5_beds:
        clipped_bed = bed.replace(".bed", "_clipped.bed")
        exp5_clipped.append(clipped_bed)

        # Adjusts any coordinates exceeding chromosome lengths using awk
        cmd = (
            f"awk 'NR==FNR{{len[$1]=$2; next}} "
            f"$3>len[$1]{{$3=len[$1]}} $2<len[$1]' {genome_file} {bed} > {clipped_bed}"
        )
        os.system(cmd)
        print(f"Clipped BED saved: {clipped_bed}")

        # Generates raw FASTA sequences using bedtools
        raw_fasta = bed.replace(".bed", "_raw.fa")
        exp5_fastas.append(raw_fasta)
        get_sequences_from_bed("reference/hg38.fa", clipped_bed, raw_fasta)

    # Saves clipped files
    blood_clipped, body_fluid_clipped = exp5_clipped
    blood_raw, body_fluid_raw = exp5_fastas

    # Step 6: generates negative sequences for Exp5
    # Negative sequences are genomic regions that do not overlap peaks
    neg_gen = NegativeGenerator(genome="reference/hg38.fa", genome_file=genome_file)

    # Training negatives
    exp5_neg_bed = neg_gen.generate_sliding_windows(clean_bed=blood_clipped, X=X, max_negatives=6250)
    exp5_neg_fasta = "exp5_neg_raw.fa"
    neg_gen.extract_sequences(exp5_neg_bed, exp5_neg_fasta, genome_fasta="reference/hg38.fa")

    # FOUND P1 ERROR FOR EXP5: DID NOT HAVE NEGATIVE BODY FLUIDS FILE
    # Generate negative file for body fluids

    # Test negatives
    exp5_test_neg_bed = neg_gen.generate_sliding_windows(clean_bed=body_fluid_clipped, X=X, max_negatives=6250)
    exp5_test_neg_fasta = "exp5_test_neg_raw.fa"
    neg_gen.extract_sequences(exp5_test_neg_bed, exp5_test_neg_fasta, genome_fasta="reference/hg38.fa")

    # Step 7: caps exp5 samples & either pads or trims all Exp5 to be of length X, for consistency with Exp1-4
    # Training positives
    pad_or_trim_fasta_biopython(blood_raw, "exp5_pos.fa", X)
    # Training negatives
    pad_or_trim_fasta_biopython(exp5_neg_fasta, "exp5_neg.fa", X)
    # Test positives
    pad_or_trim_fasta_biopython(body_fluid_raw, "exp5_test_pos.fa", X)
    # Trim negative body fluid file
    pad_or_trim_fasta_biopython(exp5_test_neg_fasta, "exp5_test_neg.fa", X)  

    # Debugging
    print("Exp5 sequences padded/truncated to length X =", X)
    for record in SeqIO.parse("exp5_pos.fa", "fasta"):
        assert len(record.seq) == X
    for record in SeqIO.parse("exp5_neg.fa", "fasta"):
        assert len(record.seq) == X

    # Step 8: create Datasets for all experiments
    dataset = SequenceDataset(pos_file="final_pos.fa", neg_file="final_neg.fa")
    exp5_train_dataset = SequenceDataset(pos_file="exp5_pos.fa", neg_file="exp5_neg.fa")
    exp5_test_dataset = SequenceDataset(pos_file="exp5_test_pos.fa", neg_file="exp5_test_neg.fa")

    # Must downsample positives to match negatives
    exp5_train_dataset = balance_dataset(exp5_train_dataset, min(6250, len(exp5_train_dataset)))
    exp5_test_dataset = balance_dataset(exp5_test_dataset, min(6250, len(exp5_test_dataset)))
    
    print("Exp5 train size:", len(exp5_train_dataset))
    print("Exp5 test size:", len(exp5_test_dataset))

    # Debugging
    print("Dataset size (NOT for exp5):", len(dataset))
    print("Example item:", dataset[0])

    # Splits dataset into train/val/test
    # Total values must equal 1
    total_len = len(dataset)

    # Training: 70%
    train_len = int(0.7 * total_len)

    # Validation: 15%
    val_len = int(0.15 * total_len)

    # Testing: 15% (remaining % from subtracting training and validation rates from 1)
    test_len = total_len - train_len - val_len

    # Randomly shuffles and splits the different dataset phases
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_len, val_len, test_len])

    # Step 9: experiment hyperparameters
    exp_config = [
        # Exp 1: train using initial hyperparameters
        {"kernel_size": 5, "learning_rate": 0.001, "batch_size": 64},
        # Exp 2: kernel size variation
        {"kernel_size": 11, "learning_rate": 0.001, "batch_size": 64},
        # Exp 3: learning rate variation
        {"kernel_size": 5, "learning_rate": 0.01, "batch_size": 64},
        # Ep 4: batch size variation3
        {"kernel_size": 5, "learning_rate": 0.001, "batch_size": 16},
        # Exp 5: cross-experiment generalization and overfitting prevention 
        {"kernel_size": 5, "learning_rate": 0.001, "batch_size": 64}
    ]

    # Step 10: train and evaluate models
    # Runs experiments #1-5
    for i, config in enumerate(exp_config, 1):
        print(f"=== Experiment {i} ===")

        # All experiments use same sequence length
        seq_len = X

        # Chooses which dataset to use
        # Exp1-4 use inital splits
        if i <= 4:
            train_data, val_data, test_data = train_dataset, val_dataset, test_dataset
        # Exp5 uses cross-tissue data
        else:
            train_data, val_data, test_data = exp5_train_dataset, None, exp5_test_dataset

        # Create DataLoaders for batching with parallel CPU loading
        train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True, num_workers=4)
        test_loader = DataLoader(test_data, batch_size=config["batch_size"], shuffle=False, num_workers=4)

        # Validation data is only used for Exp5
        if val_data:
            val_loader = DataLoader(val_data, batch_size=config["batch_size"], shuffle=False, num_workers=4)
        else:
            # Exp1-4 do not use validation loader
            val_loader = None

        # Build model
        model = Net(seq_len=seq_len, kernel_size=config["kernel_size"])
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

        # Initialize Trainer                Added exp_name so writer writes in the right folder
        trainer = Train(model=model, train_loader=train_loader, val_loader=val_loader, optimizer=optimizer, num_epochs=5, exp_name=f"Experiment_{i}")

        # Log model graph before training loop
        # Shape matches CNN input
        test_input = torch.zeros(1, 4, seq_len).to(device)
        trainer.writer.add_graph(trainer.model, test_input)

        # Training loop
        for epoch in range(trainer.num_epochs):
            train_loss, train_acc = trainer.train_epoch(epoch)

            # Only evaluate if val_loader exists (exp5)
            if val_loader:
                val_loss, val_acc = trainer.val_epoch(epoch)
                print(
                    f"Epoch {epoch+1}/{trainer.num_epochs} - "
                    f"Train loss: {train_loss:.4f}, Train acc: {train_acc:.4f} | "
                    f"Val loss: {val_loss:.4f}, Val acc: {val_acc:.4f}"
                )
            # Exp1-4 do not use validation data
            else:
                print(
                    f"Epoch {epoch+1}/{trainer.num_epochs} - "
                    f"Train loss: {train_loss:.4f}, Train acc: {train_acc:.4f}"
                )

            # Evaluates on test set
            test_loss, test_acc = trainer.test_model(test_loader)
            print(f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")

            # Save best model if accuracy improved
            trainer.save_best_model(test_acc, epoch, exp_name=f"Experiment_{i}")

            # Test accuracy and loss are now added to the Tensorboard
            trainer.writer.add_scalar("Loss/test", test_loss, epoch)
            trainer.writer.add_scalar("Accuracy/test", test_acc, epoch)

            # Graph metrics and confusion matrix
            trainer.graph_metrics(exp_name=f"Experiment {i}")
            trainer.plot_confusion_matrix(test_loader, exp_name=f"Experiment {i}", epoch=epoch)

    # All epochs are recorded, close out writer
    trainer.writer.close()


if __name__ == "__main__":
    main()