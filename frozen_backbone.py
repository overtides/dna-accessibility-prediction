# frozen_backbone.py
# Train a model with a frozen convolutional backbone on a new tissue dataset.

import argparse
import glob
import subprocess

import random
import numpy as np

import torch
import torch.nn as nn

from Bio import SeqIO
from torch.utils.data import DataLoader

from splits import get_chromosomes, split_by_chromosome, check_no_chromosome_overlap

from modeling.model import Net
from modeling.train import Train
from modeling.custom_dataloader import SequenceDataset
from modeling.checkpoints import load_checkpoint

from preprocessing.genomic_preprocessor import GenomicPreprocessor
from preprocessing.sequence_processor import SequenceProcessor

from modeling.device import get_device
from main import balance_dataset
from config import load_config, save_config, save_run_record
from paths import RUNS_DIR, resolve_path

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

def find_best_model(exp_name="Experiment_1"):
    # Prefer the standard best.pth; fall back to older best_epoch<N>.pth files.
    checkpoint_dir = resolve_path(f"runs/{exp_name}/checkpoints")

    if (checkpoint_dir / "best.pth").is_file():
        best = str(checkpoint_dir / "best.pth")

    else:
        checkpoint_pattern = str(checkpoint_dir / "best_epoch*.pth")
        matches = glob.glob(checkpoint_pattern)

        if not matches:
            raise FileNotFoundError(
                f"No checkpoint found for {exp_name} in {checkpoint_dir}. "
                "Try running main.py first."
            )

        best = max(
            matches,
            key=lambda path: int(path.split("_epoch")[-1].split(".pth")[0])
        )

    print(f"Checkpoint used: {best}")
    return best

def main(config_path=None):
    # Experiment configuration comes from the shared config (see config.py).
    cfg = load_config(config_path)
    fz = cfg.frozen
    
    set_seed(cfg.seed)

    generator = torch.Generator()

    if cfg.seed is not None:
        generator.manual_seed(cfg.seed)

    else:
        generator.seed()

    pre_cfg = cfg.preprocessing

    BED_FILE = resolve_path(fz.bed_file)
    EXP_NAME = fz.exp_name
    KERNEL_SIZE = fz.kernel_size
    EPOCHS = fz.epochs
    BATCH_SIZE = fz.batch_size
    LR = fz.learning_rate
    
    device = get_device()
    
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    save_config(cfg, RUNS_DIR / f"{EXP_NAME}_config_used.json")

    # Prepare chromosome sizes from the reference genome.
    preprocessor = GenomicPreprocessor(pre_cfg.reference_genome)
    preprocessor.setup()
    genome_file = preprocessor.genome_file

    clipped_bed = resolve_path(f"runs/{BED_FILE.stem}_clipped{BED_FILE.suffix}")

    awk_script = ("NR==FNR {len[$1]=$2; next} $3>len[$1] {$3=len[$1]} $2<len[$1]")
    
    with clipped_bed.open("w") as out:
        subprocess.run(["awk", awk_script, str(genome_file), str(BED_FILE)], stdout=out, check=True)
    print(f"Clipped bed file saved: {clipped_bed}")

    # Extract positive DNA sequences.
    raw_fasta = resolve_path(f"runs/{BED_FILE.stem}_raw.fa")

    subprocess.run(
        [
            "bedtools", "getfasta",
            "-fi", str(preprocessor.genome),
            "-bed", str(clipped_bed),
            "-fo", str(raw_fasta)
        ], check=True)

    print(f"FASTA saved: {raw_fasta}")

    lengths = []

    for r in SeqIO.parse(str(raw_fasta), "fasta"):
        lengths.append(len(r.seq))

    if not lengths:
        raise ValueError("No sequences found in the extracted FASTA file.")

    SEQ_LEN = int(sum(lengths) / len(lengths))
    print(f"New organ sequence length X = {SEQ_LEN}")

    seq_processor = SequenceProcessor()

    frozen_pos = resolve_path("runs/frozen_pos.fa")
    seq_processor.trim_and_filter(raw_fasta, frozen_pos, SEQ_LEN, max_sequences=pre_cfg.max_positives)

    neg_bed = preprocessor.generate_sliding_windows(clipped_bed, SEQ_LEN, max_negatives=pre_cfg.max_negatives)

    frozen_neg_raw = resolve_path("runs/frozen_neg_raw.fa")
    preprocessor.extract_sequences(neg_bed, frozen_neg_raw)

    frozen_neg = resolve_path("runs/frozen_neg.fa")
    seq_processor.trim_and_filter(frozen_neg_raw, frozen_neg, SEQ_LEN, max_sequences=pre_cfg.max_negatives)
    
    dataset = SequenceDataset(pos_file=frozen_pos, neg_file=frozen_neg)

    # Chromosome for every item in the unbalanced dataset (all positives, then all negatives)
    all_chroms = get_chromosomes(frozen_pos) + get_chromosomes(frozen_neg)

    if len(all_chroms) != len(dataset):
        raise ValueError(f"Chromosome list ({len(all_chroms)}) does not match dataset size ({len(dataset)})")

    dataset = balance_dataset(dataset, pre_cfg.balance_count)
    print(f"Balanced dataset size: {len(dataset)}")

    # balance_dataset returns a shuffled Subset, so look up each item's chromosome through its original index
    chroms = []

    for original_index in dataset.indices:
        chroms.append(all_chroms[original_index])

    # Split by chromosome so similar neighboring sequences stay in the same split
    train_dataset, validation_dataset, test_dataset = split_by_chromosome(dataset, chroms, set(cfg.split.val_chroms), set(cfg.split.test_chroms))

    if len(validation_dataset) == 0:
        raise ValueError("Validation split is empty. Check cfg.split.val_chroms.")

    check_no_chromosome_overlap(chroms, train_dataset, validation_dataset, test_dataset)

    train_length = len(train_dataset)
    validation_length = len(validation_dataset)
    test_length = len(test_dataset)

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=cfg.num_workers, generator=generator)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=cfg.num_workers)

    print(f"Train: {train_length}, Val: {validation_length}, Test: {test_length}")
    
    # Load the pretrained convolutional weights.
    best_model = find_best_model(fz.pretrained_exp_name)
    model = Net(seq_len=SEQ_LEN, kernel_size=KERNEL_SIZE).to(device)

    state_dict = load_checkpoint(best_model, device=device)["model_state_dict"]

    # Exclude fully connected layers because their dimensions may differ.
    filtered_state_dict = {key: value
                           for key, value in state_dict.items()
                           if not key.startswith("fc")}

    model.load_state_dict(filtered_state_dict, strict=False)
    print(f"Loaded convolution weights from {best_model}")

    # Freeze the convolutional backbone.
    frozen_layers = [model.conv1, model.pool1, model.conv2, model.pool2, model.conv3, model.pool3]
    
    for layer in frozen_layers:
        for param in layer.parameters():
            param.requires_grad = False

    print("Convolutional layers successfully frozen")

    # Reinitialize and unfreeze the fully connected layers.
    nn.init.kaiming_normal_(model.fc1.weight)
    nn.init.zeros_(model.fc1.bias)
    nn.init.kaiming_normal_(model.fc2.weight)
    nn.init.zeros_(model.fc2.bias)

    for param in model.fc1.parameters():
        param.requires_grad = True

    for param in model.fc2.parameters():
        param.requires_grad = True

    print("FC layers successfully reinitialized and unfrozen")

    # Confirm trainable parameters.
    for name, param in model.named_parameters():
        print(f"{name}: requires_grad={param.requires_grad}")

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)

    trainer = Train(model=model, train_loader=train_loader, val_loader=validation_loader, optimizer=optimizer, num_epochs=EPOCHS, device=device, exp_name=EXP_NAME)
    
    # Log the model graph.
    example_input = torch.zeros(1, 4, SEQ_LEN).to(device)
    trainer.writer.add_graph(trainer.model, example_input)

    # Train and evaluate the frozen-backbone model.
    history = []

    for epoch in range(EPOCHS):
        train_loss, train_acc = trainer.train_epoch(epoch)
        val_loss, val_acc = trainer.val_epoch(epoch)

        history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc})

        trainer.writer.add_scalar("Loss/train", train_loss, epoch)
        trainer.writer.add_scalar("Loss/val", val_loss, epoch)

        trainer.save_best_model(val_acc, epoch, exp_name=EXP_NAME, metrics={
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            },)
        
        print(f"Epoch {epoch + 1}/{trainer.num_epochs}:"
              f"Train loss: {train_loss:.4f}, Train acc: {train_acc:.4f} | "
              f"Validation loss: {val_loss:.4f}, Validation acc: {val_acc:.4f}")

        # Early stopping
        if trainer.early_stopping(val_loss):
            print(f"Early stopping at epoch {epoch + 1}")
            break


    # Evaluate the selected best checkpoint on the held-out test set.
    trainer.plot_best_confusion_matrix(test_loader, exp_name=EXP_NAME)

    best_state = load_checkpoint(find_best_model(EXP_NAME), device=device)["model_state_dict"]
    trainer.model.load_state_dict(best_state)

    test_loss, test_acc = trainer.test_model(test_loader)
    print(f"Final test loss: {test_loss:.4f}, Final test acc: {test_acc:.4f}")

    save_run_record(trainer.exp_dir / "results.json", cfg, EXP_NAME, EXP_NAME, history,
        extra={**vars(fz), "seq_len": SEQ_LEN, "pretrained_checkpoint": str(best_model), "final_test_loss": test_loss, "final_test_acc": test_acc,},)

    trainer.writer.close()
    print("Frozen backbone experiment finished")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train with a frozen convolutional backbone.")
    parser.add_argument("--config", default=None, help="Path to a JSON config file (defaults are used if omitted).")
    args = parser.parse_args()
 
    main(args.config)