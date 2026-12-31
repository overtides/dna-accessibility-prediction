# main.py
# Coordinates the DNA accessibility prediction pipeline, including genomic preprocessing, dataset preparation, model training, and evaluation.

import argparse
import random
import subprocess
import torch
import torch.nn as nn

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from splits import get_chromosomes, split_by_chromosome, check_no_chromosome_overlap

from Bio import SeqIO
from Bio.Seq import Seq

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from modeling.device import get_device
from preprocessing.genomic_preprocessor import GenomicPreprocessor
from experiment_pipeline import ExperimentPipeline
from modeling.custom_dataloader import SequenceDataset
from modeling.checkpoints import load_checkpoint
from modeling.model import Net
from modeling.train import Train

from config import load_config, save_config, save_run_record
from paths import RUNS_DIR, resolve_path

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

def clip_bed_and_extract(bed_file, preprocessor):
    clipped_bed = preprocessor.clean_bed(bed_file)

    raw_fasta = resolve_path(f"runs/{resolve_path(bed_file).stem}_raw.fa")

    preprocessor.extract_sequences(clipped_bed, raw_fasta)

    return clipped_bed, raw_fasta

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

def set_seed(seed):
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

def plot_experiment_comparison():
    import json
    import math
    import numpy as np
    import matplotlib.pyplot as plt

    experiments = []

    for folder in sorted(RUNS_DIR.glob("Experiment_*")):
        results_file = folder / "results.json"
        evaluation_file = folder / "evaluation_metrics.json"

        if not results_file.exists() or not evaluation_file.exists():
            continue

        with results_file.open() as f:
            results = json.load(f)

        with evaluation_file.open() as f:
            evaluation = json.load(f)

        settings = results.get("settings", {})

        if settings.get("cross_cell_type", False):
            continue

        tn, fp, fn, tp = np.asarray(
            evaluation["confusion_matrix"]
        ).ravel()

        denominator = math.sqrt(
            (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        )

        mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0

        experiments.append({
            "name": results.get("name", folder.name),
            "metrics": {
                "Accuracy": settings["final_test_acc"],
                "Precision": evaluation["precision"],
                "Recall": evaluation["recall"],
                "F1-score": evaluation["f1"],
                "Specificity": evaluation["specificity"],
                "MCC": mcc,
            }
        })

    if not experiments:
        print("No experiment results found for comparison.")
        return

    metric_names = list(experiments[0]["metrics"].keys())
    names = [e["name"] for e in experiments]

    x = np.arange(len(names))
    width = 0.8 / len(metric_names)

    fig, ax = plt.subplots(figsize=(max(11, len(names) * 2.5), 6))

    for i, metric in enumerate(metric_names):
        scores = [e["metrics"][metric] for e in experiments]
        offset = (i - (len(metric_names) - 1) / 2) * width

        bars = ax.bar(x + offset, scores, width, label=metric)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)

    ax.set_xlabel("Experiment")
    ax.set_ylabel("Test score")
    ax.set_title("Test Performance Comparison Across Experiments")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper left", ncol=3)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(RUNS_DIR / "experiment_comparison.png", dpi=300)
    plt.close(fig)

    print("Experiment comparison saved to runs/experiment_comparison.png")

def main(config_path=None):
    cfg = load_config(config_path)
    device = get_device()

    print(f"Loaded config: {config_path}")
    print(f"Loaded seed: {cfg.seed}")

    set_seed(cfg.seed)

    generator = torch.Generator()

    if cfg.seed is not None:
        generator.manual_seed(cfg.seed)

    else:
        generator.seed()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    save_config(cfg, RUNS_DIR / "config_used.json")

    pre_cfg = cfg.preprocessing

    # Step 1: prepare reference genome.
    preprocessor = GenomicPreprocessor(pre_cfg.reference_genome)
    preprocessor.setup()

    # Step 2: clip BED files and generate FASTA sequences.
    clipped_beds = []
    raw_fastas = []

    for bed in cfg.beds:
        clipped_bed, raw_fasta = clip_bed_and_extract(bed, preprocessor)
        clipped_beds.append(clipped_bed)
        raw_fastas.append(raw_fasta)

    # Step 3: run experiments 1-N (one per BED).
    n_standard = len(cfg.beds)
    pipeline = ExperimentPipeline(preprocessor, raw_fastas, pre_cfg)

    for i in range(n_standard):
        X = pipeline.run(clipped_beds[i], i + 1, raw_fastas[i])
        print(f"Experiment {i + 1} used trimming length X = {X}")

    # Step 4: create final dataset.
    create_final_dataset(exp_count=n_standard, pos_total=pre_cfg.final_pos_total, neg_total=pre_cfg.final_neg_total)

    # Step 5: prepare cross-cell-type experiment.
    exp5_clipped = []
    exp5_fastas = []

    for bed in cfg.cross_cell_type_beds:
        clipped_bed, raw_fasta = clip_bed_and_extract(bed, preprocessor)
        exp5_clipped.append(clipped_bed)
        exp5_fastas.append(raw_fasta)

    blood_clipped, body_fluid_clipped = exp5_clipped
    blood_raw, body_fluid_raw = exp5_fastas

    # Step 6: generate negative sequences for Exp5.
    exp5_neg_bed = preprocessor.generate_sliding_windows(clean_bed=blood_clipped, X=X, max_negatives=pre_cfg.max_negatives)
    exp5_neg_fasta = resolve_path("runs/exp5_neg_raw.fa")
    preprocessor.extract_sequences(exp5_neg_bed, exp5_neg_fasta)

    exp5_test_neg_bed = preprocessor.generate_sliding_windows(clean_bed=body_fluid_clipped, X=X, max_negatives=pre_cfg.max_negatives)
    exp5_test_neg_fasta = resolve_path("runs/exp5_test_neg_raw.fa")
    preprocessor.extract_sequences(exp5_test_neg_bed, exp5_test_neg_fasta)

    # Step 7: pad or trim Exp5 sequences to length X.
    seq_processor = pipeline.seq

    seq_processor.trim_and_filter(blood_raw, resolve_path("runs/exp5_pos.fa"), X, max_sequences=pre_cfg.max_positives)
    seq_processor.trim_and_filter(exp5_neg_fasta, resolve_path("runs/exp5_neg.fa"), X, max_sequences=pre_cfg.max_negatives)
    seq_processor.trim_and_filter(body_fluid_raw, resolve_path("runs/exp5_test_pos.fa"), X, max_sequences=pre_cfg.max_positives)
    seq_processor.trim_and_filter(exp5_test_neg_fasta, resolve_path("runs/exp5_test_neg.fa"), X, max_sequences=pre_cfg.max_negatives)

    print("Exp5 sequences filtered/trimmed to length X =", X)

    for record in SeqIO.parse(str(resolve_path("runs/exp5_pos.fa")), "fasta"):
        assert len(record.seq) == X

    for record in SeqIO.parse(str(resolve_path("runs/exp5_neg.fa")), "fasta"):
        assert len(record.seq) == X

    # Step 8: create datasets.
    dataset = SequenceDataset(pos_file=resolve_path("runs/final_pos.fa"), neg_file=resolve_path("runs/final_neg.fa"))
    exp5_train_dataset = SequenceDataset(pos_file=resolve_path("runs/exp5_pos.fa"), neg_file=resolve_path("runs/exp5_neg.fa"))
    exp5_test_dataset = SequenceDataset(pos_file=resolve_path("runs/exp5_test_pos.fa"), neg_file=resolve_path("runs/exp5_test_neg.fa"))

    exp5_all_chroms = get_chromosomes("runs/exp5_pos.fa") + get_chromosomes("runs/exp5_neg.fa")

    exp5_train_dataset = balance_dataset(exp5_train_dataset, min(pre_cfg.balance_count, len(exp5_train_dataset)))
    exp5_test_dataset = balance_dataset(exp5_test_dataset, min(pre_cfg.balance_count, len(exp5_test_dataset)))

    exp5_train_chroms = []

    for i in exp5_train_dataset.indices:
        chrom = exp5_all_chroms[i]
        exp5_train_chroms.append(chrom)
    
    print("Exp5 train size:", len(exp5_train_dataset))
    print("Exp5 test size:", len(exp5_test_dataset))
    print("Dataset size (NOT for exp5):", len(dataset))
    print("Example item:", dataset[0])

    # Split by chromosome
    chroms = get_chromosomes("runs/final_pos.fa") + get_chromosomes("runs/final_neg.fa")

    if len(chroms) != len(dataset):
        raise ValueError(f"Chromosome list ({len(chroms)}) does not match dataset size ({len(dataset)})")

    train_dataset, val_dataset, test_dataset = split_by_chromosome(dataset, chroms, set(cfg.split.val_chroms), set(cfg.split.test_chroms))

    if len(val_dataset) == 0:
        raise ValueError("Validation split is empty. Check cfg.split.val_chroms.")

    check_no_chromosome_overlap(chroms, train_dataset, val_dataset, test_dataset)

    print(f"Train/val/test sizes: {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}")
    # Step 9: train and evaluate models (settings come from cfg.experiments).
    for i, exp in enumerate(cfg.experiments, 1):
        exp_name = f"Experiment_{i}"
        print(f"=== Experiment {i} ===")
        seq_len = X

        if i <= n_standard:
            train_data, val_data, test_data = train_dataset, val_dataset, test_dataset

        else:
            train_data, val_data, _ = split_by_chromosome(
                exp5_train_dataset,
                exp5_train_chroms,
                set(cfg.split.val_chroms),
                set(),
            )

            if len(val_data) == 0:
                raise ValueError("Experiment 5 validation split is empty. Check cfg.split.val_chroms.")

            test_data = exp5_test_dataset

        train_loader = DataLoader(train_data, batch_size=exp.batch_size, shuffle=True, num_workers=cfg.num_workers, generator=generator)
        test_loader = DataLoader(test_data, batch_size=exp.batch_size, shuffle=False, num_workers=cfg.num_workers)

        val_loader = DataLoader(val_data,batch_size=exp.batch_size, shuffle=False, num_workers=cfg.num_workers,)

        model = Net(seq_len=seq_len, kernel_size=exp.kernel_size).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=exp.learning_rate)

        trainer = Train(model=model, train_loader=train_loader, val_loader=val_loader, optimizer=optimizer, num_epochs=exp.epochs, device=device,exp_name=exp_name, patience=exp.patience)

        test_input = torch.zeros(1, 4, seq_len).to(device)
        trainer.writer.add_graph(trainer.model, test_input)

        history = []

        for epoch in range(trainer.num_epochs):
            train_loss, train_acc = trainer.train_epoch(epoch)
            record = {"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc}

            val_loss, val_acc = trainer.val_epoch(epoch)
            record.update(val_loss=val_loss, val_acc=val_acc)

            print(
                f"Epoch {epoch + 1}/{trainer.num_epochs} - "
                f"Train loss: {train_loss:.4f}, "
                f"Train acc: {train_acc:.4f} | "
                f"Val loss: {val_loss:.4f}, "
                f"Val acc: {val_acc:.4f}",)
            
            history.append(record)

            metrics = {}

            for k, v in record.items():
                if k != "epoch":
                    metrics[k] = v

            trainer.save_best_model(val_acc, epoch, exp_name=exp_name, metrics=metrics)

        # Early stopping based on validation loss
            if trainer.early_stopping(val_loss):
                print(f"Training stopped at epoch {epoch + 1}")
                break

        
        # Save final training and validation graphs after all epochs.
        trainer.graph_metrics(exp_name=f"Experiment {i}")
        trainer.graph_f1(exp_name=f"Experiment {i}")

        best_state = load_checkpoint(str(trainer.exp_dir / "checkpoints" / "best.pth"), device=device)["model_state_dict"]
        trainer.model.load_state_dict(best_state)

        trainer.plot_best_confusion_matrix(test_loader, exp_name=f"Experiment {i}")

        test_loss, test_acc = trainer.test_model(test_loader)
        print(f"Final test loss: {test_loss:.4f}, Final test acc: {test_acc:.4f}")       

        # Save this experiment's settings next to its results.
        save_run_record(
            trainer.exp_dir / "results.json",
            cfg,
            i,
            exp_name,
            history,
            extra={
                **vars(exp),
                "seq_len": seq_len,
                "cross_cell_type": i > n_standard,
                "final_test_loss": test_loss,
                "final_test_acc": test_acc,
            },
        )

        trainer.writer.close()
    
        # Generate comparison after all experiments finish
        plot_experiment_comparison()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the DNA accessibility prediction pipeline.")
    parser.add_argument("--config", default=None, help="Path to a JSON config file (defaults are used if omitted).")
    args = parser.parse_args()

    main(args.config)