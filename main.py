# main.py
# Coordinates the DNA accessibility prediction pipeline, including genomic preprocessing, dataset preparation, model training, and evaluation.

import random
import subprocess
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import random_split, DataLoader
from Bio import SeqIO
from Bio.Seq import Seq

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from preprocessing.negative_generator import NegativeGenerator
from preprocessing.genome_manager import GenomeManager
from experiment_pipeline import ExperimentPipeline
from modeling.custom_dataloader import SequenceDataset
from modeling.model import Net
from modeling.train import Train

from paths import RUNS_DIR, resolve_path

# Uses CPU version of PyTorch by default
device = torch.device("cpu")

def get_sequences_from_bed(fasta_file, bed_file, out_fasta):
    fasta_file = resolve_path(fasta_file)
    bed_file = resolve_path(bed_file)
    out_fasta = resolve_path(out_fasta)

    if not fasta_file.is_file():
        raise FileNotFoundError(f"Reference genome not found: {fasta_file}")

    if not bed_file.is_file():
        raise FileNotFoundError(f"BED file not found: {bed_file}")

    out_fasta.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "bedtools", "getfasta",
            "-fi", str(fasta_file),
            "-bed", str(bed_file),
            "-fo", str(out_fasta)
        ], check=True)
    
    print(f"FASTA saved: {out_fasta}")

def create_final_dataset(exp_count=4, pos_total=25000, neg_total=25000):
    final_pos = []
    final_neg = []

    for i in range(1, exp_count + 1):
        # Load positive sequences
        pos_fasta = resolve_path(f"runs/exp{i}_pos.fa")
        neg_fasta = resolve_path(f"runs/exp{i}_neg.fa")

        final_pos.extend(SeqIO.parse(str(pos_fasta), "fasta"))
        final_neg.extend(SeqIO.parse(str(neg_fasta), "fasta"))

    if len(final_pos) > pos_total:
        final_pos = random.sample(final_pos, pos_total)

    if len(final_neg) > neg_total:
        final_neg = random.sample(final_neg, neg_total)

    final_pos_file = resolve_path("runs/final_pos.fa")
    final_neg_file = resolve_path("runs/final_neg.fa")

    SeqIO.write(final_pos, str(final_pos_file), "fasta")
    SeqIO.write(final_neg, str(final_neg_file), "fasta")

    print(f"Final positive sequences: {len(final_pos)}")
    print(f"Final negative sequences: {len(final_neg)}")

def pad_or_trim_fasta_biopython(input_fasta, output_fasta, X):
    input_fasta = resolve_path(input_fasta)
    output_fasta = resolve_path(output_fasta)

    if not input_fasta.is_file():
        raise FileNotFoundError(f"FASTA file not found: {input_fasta}")

    output_fasta.parent.mkdir(parents=True, exist_ok=True)

    new_records = []

    for record in SeqIO.parse(input_fasta, "fasta"):
        seq = str(record.seq).upper()

        if len(seq) < X:
            seq += "N" * (X - len(seq))
        else:
            seq = seq[:X]

        record.seq = Seq(seq)
        new_records.append(record)

    SeqIO.write(new_records, str(output_fasta), "fasta")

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
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: prepare BED files and reference genome.

    beds = [
        "ENCFF742CTJ.bed",
        "ENCFF351SNL.bed",
        "ENCFF990FZY.bed",
        "ENCFF678EOZ.bed"
    ]

    genome = GenomeManager("reference/hg38.fa")
    genome.setup()
    genome_file = genome.genome_file

    clipped_beds = []
    raw_fastas = []

    # Step 2: clip BED files and generate FASTA sequences.
    for bed in beds:
        bed = resolve_path(bed)

        if not bed.is_file():
            raise FileNotFoundError(f"BED file not found: {bed}")

        clipped_bed = resolve_path(f"runs/{bed.stem}_clipped.bed")
        clipped_beds.append(clipped_bed)

        awk_script = ('NR==FNR {len[$1]=$2; next} $3>len[$1] {$3=len[$1]} $2<len[$1]')

        with clipped_bed.open("w") as out:
            subprocess.run(["awk", awk_script, str(genome_file), str(bed)], stdout=out, check=True)

        print(f"Clipped BED saved: {clipped_bed}")

        raw_fasta = resolve_path(f"runs/{bed.stem}_raw.fa")
        raw_fastas.append(raw_fasta)

        get_sequences_from_bed(genome.genome, clipped_bed, raw_fasta)

    # Step 3: run experiments 1-4.
    pipeline = ExperimentPipeline(genome.genome, genome_file, raw_fastas)

    for i in range(4):
        X = pipeline.run(clipped_beds[i], i + 1, raw_fastas[i])
        print(f"Experiment {i + 1} used trimming length X = {X}")

    # Step 4: create final dataset.
    create_final_dataset()

    # Step 5: prepare cross-tissue experiment.
    exp5_beds = ["ENCFF838MJD.bed", "ENCFF478ZBE.bed"]
    exp5_clipped = []
    exp5_fastas = []

    for bed in exp5_beds:
        bed = resolve_path(bed)

        if not bed.is_file():
            raise FileNotFoundError(f"BED file not found: {bed}")

        clipped_bed = resolve_path(f"runs/{bed.stem}_clipped.bed")
        exp5_clipped.append(clipped_bed)

        awk_script = ('NR==FNR {len[$1]=$2; next} $3>len[$1] {$3=len[$1]} $2<len[$1]')

        with clipped_bed.open("w") as out:
            subprocess.run(["awk", awk_script, str(genome_file), str(bed)], stdout=out, check=True)

        print(f"Clipped BED saved: {clipped_bed}")

        raw_fasta = resolve_path(f"runs/{bed.stem}_raw.fa")
        exp5_fastas.append(raw_fasta)

        get_sequences_from_bed(genome.genome, clipped_bed, raw_fasta)

    blood_clipped, body_fluid_clipped = exp5_clipped
    blood_raw, body_fluid_raw = exp5_fastas

    # Step 6: generate negative sequences for Exp5.
    neg_gen = NegativeGenerator(genome_file)

    exp5_neg_bed = neg_gen.generate_sliding_windows(clean_bed=blood_clipped, X=X, max_negatives=6250)
    exp5_neg_fasta = resolve_path("runs/exp5_neg_raw.fa")
    neg_gen.extract_sequences(exp5_neg_bed, exp5_neg_fasta, genome.genome)

    exp5_test_neg_bed = neg_gen.generate_sliding_windows(clean_bed=body_fluid_clipped, X=X, max_negatives=6250)
    exp5_test_neg_fasta = resolve_path("runs/exp5_test_neg_raw.fa")
    neg_gen.extract_sequences(exp5_test_neg_bed, exp5_test_neg_fasta, genome.genome)

    # Step 7: pad or trim Exp5 sequences to length X.
    pad_or_trim_fasta_biopython(blood_raw, "runs/exp5_pos.fa", X)
    pad_or_trim_fasta_biopython(exp5_neg_fasta, "runs/exp5_neg.fa", X)
    pad_or_trim_fasta_biopython(body_fluid_raw, "runs/exp5_test_pos.fa", X)
    pad_or_trim_fasta_biopython(exp5_test_neg_fasta, "runs/exp5_test_neg.fa", X)  

    print("Exp5 sequences padded/truncated to length X =", X)

    for record in SeqIO.parse(str(resolve_path("runs/exp5_pos.fa")), "fasta"):
        assert len(record.seq) == X

    for record in SeqIO.parse(str(resolve_path("runs/exp5_neg.fa")), "fasta"):
        assert len(record.seq) == X

    # Step 8: create datasets.
    dataset = SequenceDataset(pos_file=resolve_path("runs/final_pos.fa"), neg_file=resolve_path("runs/final_neg.fa"))
    exp5_train_dataset = SequenceDataset(pos_file=resolve_path("runs/exp5_pos.fa"), neg_file=resolve_path("runs/exp5_neg.fa"))
    exp5_test_dataset = SequenceDataset(pos_file=resolve_path("runs/exp5_test_pos.fa"), neg_file=resolve_path("runs/exp5_test_neg.fa"))

    exp5_train_dataset = balance_dataset(exp5_train_dataset, min(6250, len(exp5_train_dataset)))
    exp5_test_dataset = balance_dataset(exp5_test_dataset, min(6250, len(exp5_test_dataset)))
    
    print("Exp5 train size:", len(exp5_train_dataset))
    print("Exp5 test size:", len(exp5_test_dataset))
    print("Dataset size (NOT for exp5):", len(dataset))
    print("Example item:", dataset[0])

    # Splits dataset into train/val/test
    total_len = len(dataset)
    train_len = int(0.7 * total_len)
    val_len = int(0.15 * total_len)
    test_len = total_len - train_len - val_len

    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_len, val_len, test_len])

    # Step 9: experiment hyperparameters.
    exp_config = [
        {"kernel_size": 5, "learning_rate": 0.001, "batch_size": 64},
        {"kernel_size": 11, "learning_rate": 0.001, "batch_size": 64},
        {"kernel_size": 5, "learning_rate": 0.01, "batch_size": 64},
        {"kernel_size": 5, "learning_rate": 0.001, "batch_size": 16},
        {"kernel_size": 5, "learning_rate": 0.001, "batch_size": 64}
    ]

    # Step 10: train and evaluate models.
    for i, config in enumerate(exp_config, 1):
        print(f"=== Experiment {i} ===")
        seq_len = X

        if i <= 4:
            train_data, val_data, test_data = train_dataset, val_dataset, test_dataset

        else:
            train_data = exp5_train_dataset
            val_data = None
            test_data = exp5_test_dataset

        train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True, num_workers=4)
        test_loader = DataLoader(test_data, batch_size=config["batch_size"], shuffle=False, num_workers=4)

        if val_data is not None:
            val_loader = DataLoader(val_data, batch_size=config["batch_size"], shuffle=False, num_workers=4)

        else:
            val_loader = None

        model = Net(seq_len=seq_len, kernel_size=config["kernel_size"])
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

        trainer = Train(model=model, train_loader=train_loader, val_loader=val_loader, optimizer=optimizer, num_epochs=5, exp_name=f"Experiment_{i}")

        test_input = torch.zeros(1, 4, seq_len).to(device)
        trainer.writer.add_graph(trainer.model, test_input)

        for epoch in range(trainer.num_epochs):
            train_loss, train_acc = trainer.train_epoch(epoch)

            if val_loader is not None:
                val_loss, val_acc = trainer.val_epoch(epoch)
                print(
                    f"Epoch {epoch + 1}/{trainer.num_epochs} - "
                    f"Train loss: {train_loss:.4f}, "
                    f"Train acc: {train_acc:.4f} | "
                    f"Val loss: {val_loss:.4f}, "
                    f"Val acc: {val_acc:.4f}"
                )

            else:
                print(
                    f"Epoch {epoch + 1}/{trainer.num_epochs} - "
                    f"Train loss: {train_loss:.4f}, "
                    f"Train acc: {train_acc:.4f}"
                )

            test_loss, test_acc = trainer.test_model(test_loader)
            print(f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")

            trainer.save_best_model(test_acc, epoch, exp_name=f"Experiment_{i}")

            trainer.writer.add_scalar("Loss/test", test_loss, epoch)
            trainer.writer.add_scalar("Accuracy/test", test_acc, epoch)

            trainer.graph_metrics(exp_name=f"Experiment {i}")
            trainer.plot_confusion_matrix(test_loader, exp_name=f"Experiment {i}", epoch=epoch)

    trainer.writer.close()


if __name__ == "__main__":
    main()