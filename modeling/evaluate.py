# evaluate.py
# Evaluate a saved model checkpoint on its own, without retraining.

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from sklearn.metrics import matthews_corrcoef, f1_score

from config import load_config
from modeling.checkpoints import build_model_from_checkpoint, find_checkpoint, load_checkpoint
from modeling.custom_dataloader import SequenceDataset
from modeling.device import get_device
from paths import resolve_path
from splits import get_chromosomes, split_by_chromosome

SPLITS = ("test", "val", "train", "all")


def select_split(dataset, chroms, split, split_cfg):
    # Pick the requested chromosome-based split, matching how main.py splits its data.
    if split == "all":
        return dataset

    train, val, test = split_by_chromosome(
        dataset, chroms, set(split_cfg.val_chroms), set(split_cfg.test_chroms)
    )

    return {"train": train, "val": val, "test": test}[split]


def check_sequence_length(dataset, seq_len):
    base = dataset.dataset if isinstance(dataset, Subset) else dataset

    if len(base.sequences) and len(base.sequences[0]) != seq_len:
        raise ValueError(
            f"Model expects sequences of length {seq_len}, but the data has length "
            f"{len(base.sequences[0])}. Use FASTA files prepared for this model."
        )


def evaluate_model(model, loader, device=None):
    device = device or torch.device("cpu")
    model.to(device)
    model.eval()

    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_samples = 0
    tn = fp = fn = tp = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device).float().view(-1)

            outputs = model(inputs).view(-1)
            total_loss += criterion(outputs, labels).item() * labels.size(0)

            # Outputs are logits; 0 == probability 0.5
            predictions = (outputs >= 0).long()
            labels = labels.long()

            tn += ((predictions == 0) & (labels == 0)).sum().item()
            fp += ((predictions == 1) & (labels == 0)).sum().item()
            fn += ((predictions == 0) & (labels == 1)).sum().item()
            tp += ((predictions == 1) & (labels == 1)).sum().item()

            total_samples += labels.size(0)

    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty DataLoader.")

    mcc = matthews_corrcoef([0] * tn + [0] * fp + [1] * fn + [1] * tp, [0] * tn + [1] * fp + [0] * fn + [1] * tp,)
    f1 = f1_score(
        [0] * tn + [0] * fp + [1] * fn + [1] * tp,
        [0] * tn + [1] * fp + [0] * fn + [1] * tp,
        zero_division=0,
    )
    specificity = tn / (tn + fp) if tn + fp else 0.0

    return {
        "samples": total_samples,
        "loss": total_loss / total_samples,
        "accuracy": (tp + tn) / total_samples,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": f1,
        "specificity": specificity,
        "mcc": mcc,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def evaluate_checkpoint(source, which="best", pos_file="runs/final_pos.fa", neg_file="runs/final_neg.fa",
                        split="test", config_path=None, batch_size=64, seq_len=None, kernel_size=None,
                        device=None, output=None):
    device = device or get_device()
    checkpoint_path = find_checkpoint(source, which)
    checkpoint = load_checkpoint(checkpoint_path, device=device)
    model = build_model_from_checkpoint(checkpoint, device=device, seq_len=seq_len, kernel_size=kernel_size)

    pos_file = resolve_path(pos_file)
    neg_file = resolve_path(neg_file)
    dataset = SequenceDataset(pos_file=pos_file, neg_file=neg_file)

    if split != "all":
        chroms = get_chromosomes(pos_file) + get_chromosomes(neg_file)

        if len(chroms) != len(dataset):
            raise ValueError(f"Chromosome list ({len(chroms)}) does not match dataset size ({len(dataset)})")

        dataset = select_split(dataset, chroms, split, load_config(config_path).split)

    if len(dataset) == 0:
        raise ValueError(f"The '{split}' split is empty; check the split chromosomes in the config.")

    check_sequence_length(dataset, model.seq_len)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    results = evaluate_model(model, loader, device)

    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "split": split,
        "pos_file": str(pos_file),
        "neg_file": str(neg_file),
        **results,
    }

    # Save next to the run the checkpoint came from, unless told otherwise.
    if output is None and checkpoint_path.parent.name == "checkpoints":
        output = checkpoint_path.parent.parent / f"evaluation_{which}_{split}.json"

    if output is not None:
        output = Path(resolve_path(output))
        output.parent.mkdir(parents=True, exist_ok=True)

        with output.open("w") as f:
            json.dump(report, f, indent=2)

        print(f"Evaluation saved: {output}")

    print(
        f"{checkpoint_path} (epoch {checkpoint.get('epoch')}) on {split} split: "
        f"loss {results['loss']:.4f}, acc {results['accuracy']:.4f}, "
        f"precision {results['precision']:.4f}, recall {results['recall']:.4f}, F1-score: {results['f1']:.4f},"
        f"specificity {results['specificity']:.4f}, MCC {results['mcc']:.4f}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint without retraining.")
    parser.add_argument("checkpoint", help="Checkpoint file, checkpoints directory, or experiment name (e.g. Experiment_1).")
    parser.add_argument("--which", choices=["best", "last"], default="best", help="Which checkpoint to use for an experiment name or directory.")
    parser.add_argument("--pos-file", default="runs/final_pos.fa", help="Positive sequences FASTA.")
    parser.add_argument("--neg-file", default="runs/final_neg.fa", help="Negative sequences FASTA.")
    parser.add_argument("--split", choices=SPLITS, default="test", help="Chromosome split to evaluate (uses the config's split chromosomes).")
    parser.add_argument("--config", default=None, help="Path to a JSON config file (defaults are used if omitted).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=None, help="Only needed for older checkpoints that do not store model settings.")
    parser.add_argument("--kernel-size", type=int, default=None, help="Only needed for older checkpoints that do not store model settings.")
    parser.add_argument("--output", default=None, help="Where to write the JSON report (default: inside the run directory).")
    args = parser.parse_args()

    evaluate_checkpoint(
        args.checkpoint, which=args.which, pos_file=args.pos_file, neg_file=args.neg_file, split=args.split,
        config_path=args.config, batch_size=args.batch_size, seq_len=args.seq_len, kernel_size=args.kernel_size,
        output=args.output,
    )