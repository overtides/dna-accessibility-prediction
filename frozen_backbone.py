# frozen_backbone.py
# Train a model with a frozen convolutional backbone on a new tissue dataset.

import glob
import subprocess

import torch
import torch.nn as nn

from Bio import SeqIO
from torch.utils.data import DataLoader, random_split

from modeling.model import Net
from modeling.train import Train
from modeling.custom_dataloader import SequenceDataset

from preprocessing.negative_generator import NegativeGenerator
from preprocessing.genome_manager import GenomeManager

from main import pad_or_trim_fasta_biopython, balance_dataset
from paths import resolve_path


def find_best_model(exp_name="Experiment_1"):
    # Find the best checkpoint in the project runs directory.
    checkpoint_pattern = resolve_path(f"runs/best_{exp_name}_epoch*.pth")
    matches = glob.glob(str(checkpoint_pattern))

    if not matches:
        raise FileNotFoundError(
            f"No checkpoint found for {exp_name} in the runs directory. "
            "Try running main.py or grid_search.py first."
        )
    
    best = max(matches, key=lambda path: int(path.split("_epoch")[-1].split(".pth")[0]))

    print(f"Checkpoint used: {best}")
    return best

def main():
    # Experiment configuration
    BED_FILE = resolve_path("ENCFF791XKF.bed")
    EXP_NAME = "FrozenBackbone"
    KERNEL_SIZE = 5
    EPOCHS = 5
    BATCH_SIZE = 64
    LR = 0.001
    device = torch.device("cpu")

    # Prepare chromosome sizes from the reference genome.
    genome = GenomeManager("reference/hg38.fa")
    genome.setup()
    genome_file = genome.genome_file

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
            "-fi", str(genome.genome),
            "-bed", str(clipped_bed),
            "-fo", str(raw_fasta)
        ], check=True)

    print(f"FASTA saved: {raw_fasta}")

    # Calculate the average sequence length.
    lengths = []

    for r in SeqIO.parse(str(raw_fasta), "fasta"):
        lengths.append(len(r.seq))

    if not lengths:
        raise ValueError("No sequences found in the extracted FASTA file.")

    SEQ_LEN = int(sum(lengths) / len(lengths))
    print(f"New organ sequence length X = {SEQ_LEN}")

    # Trim positive sequences.
    frozen_pos = resolve_path("runs/frozen_pos.fa")
    pad_or_trim_fasta_biopython(raw_fasta, frozen_pos, SEQ_LEN)

    # Generate and extract negative sequences.
    neg_gen = NegativeGenerator(genome_file)
    neg_bed = neg_gen.generate_sliding_windows(clipped_bed, SEQ_LEN, max_negatives=6250)

    frozen_neg_raw = resolve_path("runs/frozen_neg_raw.fa")
    neg_gen.extract_sequences(neg_bed, frozen_neg_raw, genome_fasta=genome.genome)

    frozen_neg = resolve_path("runs/frozen_neg.fa")
    pad_or_trim_fasta_biopython(frozen_neg_raw, frozen_neg, SEQ_LEN)

    # Load and balance the dataset.
    dataset = SequenceDataset(pos_file=frozen_pos, neg_file=frozen_neg)
    dataset = balance_dataset(dataset, 6250)
    print(f"Balanced dataset size: {len(dataset)}")

    # Split dataset into training, validation, and test subsets.
    total_length = len(dataset)
    train_length = int(0.7 * total_length)
    validation_length = int(0.15 * total_length)
    test_length = total_length - train_length - validation_length

    split_sizes = [train_length, validation_length, test_length]

    splits = random_split(dataset, split_sizes)

    train_dataset = splits[0]
    validation_dataset = splits[1]
    test_dataset = splits[2]

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(f"Train: {train_length}, Val: {validation_length}, Test: {test_length}")

    # Load the pretrained convolutional weights.
    best_model = find_best_model("Experiment_1")
    model = Net(seq_len=SEQ_LEN, kernel_size=KERNEL_SIZE)

    state_dict = torch.load(best_model, map_location=device)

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
    for epoch in range(EPOCHS):
        train_loss, train_acc = trainer.train_epoch(epoch)
        val_loss, val_acc = trainer.val_epoch(epoch)
        test_loss, test_acc = trainer.test_model(test_loader)

        trainer.writer.add_scalar("Loss/train", train_loss, epoch)
        trainer.writer.add_scalar("Loss/val", val_loss, epoch)
        trainer.writer.add_scalar("Loss/test", test_loss, epoch)
        trainer.writer.add_scalar("Acc/test", test_acc, epoch)

        trainer.save_best_model(test_acc, epoch, exp_name=EXP_NAME)
        trainer.plot_confusion_matrix(test_loader, exp_name=EXP_NAME, epoch=epoch)

        print(f"Epoch {epoch + 1}/{trainer.num_epochs}:"
              f"Train loss: {train_loss:.4f}, Train acc: {train_acc:.4f} | "
              f"Validation loss: {val_loss:.4f}, Validation acc: {val_acc:.4f} | "
              f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")
                    
    trainer.writer.close()
    print("Frozen backbone experiment finished")

if __name__ == "__main__":
    main()