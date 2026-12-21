import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from Bio import SeqIO
from model import Net
from train import Train
from dataset import SequenceDataset
from negative_generator import NegativeGenerator
from genome_manager import GenomeManager
from main import pad_or_trim_fasta_biopython, balance_dataset


def find_best_model(exp_name="Experiment_1"):
    # Automatically find best model file
    matches = glob.glob(f"best_{exp_name}_epoch*.pth")

    # File not found
    if not matches:
        raise FileNotFoundError(f"File not found. Try running main.py or grid_search.py first.")
    
    # Use discovered file
    best = matches[0]
    print(f"Checkpoint used: {best}")
    return best

def main():
    # Setting config
    BEST_MODEL = ""
    BED_FILE = "ENCFF791XKF.bed"
    EXP_NAME = "FrozenBackbone"
    KERNEL_SIZE = 5
    EPOCHS = 5
    BATCH_SIZE = 64
    LR = 0.001
    device = torch.device("cpu")

    # Preprocess brain BED file
    genome = GenomeManager("reference/hg38.fa")
    genome.setup()
    genome_file = genome.genome_file

    # Clip BED to chromosome boundaries
    clipped_bed = BED_FILE.replace(".bed", "_clipped.bed")

    # Adjust chromosome lengths using awk
    cmd = (f"awk 'NR==FNR{{len[$1]=$2; next}} "
           f"$3>len[$1]{{$3=len[$1]}} $2<len[$1]' {genome_file} {BED_FILE} > {clipped_bed}")
    
    # Save clipped bed file
    os.system(cmd)
    print(f"Clipped bed file saved: {clipped_bed}")

    # Extract FASTA
    raw_fasta = BED_FILE.replace(".bed", "_raw.fa")
    cmd = f"bedtools getfasta -fi reference/hg38.fa -bed {clipped_bed} -fo {raw_fasta}"

    # Save positive file
    os.system(cmd)
    print(f"FASTA saved: {raw_fasta}")

    # Find file line length
    lengths = []
    for r in SeqIO.parse(raw_fasta, "fasta"):
        seq_len = len(r.seq)
        lengths.append(seq_len)
    
    # Calculate sequence length
    SEQ_LEN = int(sum(lengths) / len(lengths))
    print(f"New organ sequence length X = {SEQ_LEN}")

    # Trim to SEQ_LEN
    pad_or_trim_fasta_biopython(raw_fasta, "frozen_pos.fa", SEQ_LEN)

    # Generate negative files
    neg_gen = NegativeGenerator(genome="reference/hg38.fa", genome_file=genome_file)
    neg_bed = neg_gen.generate_sliding_windows(clean_bed=clipped_bed, X=SEQ_LEN, max_negatives=6250)
    neg_gen.extract_sequences(neg_bed, "frozen_neg_raw.fa", genome_fasta="reference/hg38.fa")
    pad_or_trim_fasta_biopython("frozen_neg_raw.fa", "frozen_neg.fa", SEQ_LEN)

    # Load dataset
    dataset = SequenceDataset(pos_file="frozen_pos.fa", neg_file="frozen_neg.fa")

    # Balance dataset to match negatives
    dataset = balance_dataset(dataset, 6250)
    print(f"Balanced dataset size: {len(dataset)}")

    # Split dataset: 70/15/15
    total_length = len(dataset)
    train_length = int(0.7 * total_length)
    validation_length = int(0.15 * total_length)
    test_length = total_length - train_length - validation_length

    split_sizes = [train_length, validation_length, test_length]

    # Randomly shuffle and split non-overlapping training subsets
    splits = random_split(dataset, split_sizes)
    train_dataset = splits[0]
    validation_dataset = splits[1]
    test_dataset = splits[2]

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(f"Train: {train_length}, Val: {validation_length}, Test: {test_length}")

    # Load model with SEQ_LEN and saved convolution weights
    BEST_MODEL = find_best_model("Experiment_1")
    model = Net(seq_len=SEQ_LEN, kernel_size=KERNEL_SIZE)

    # Load checkpoint
    state_dict = torch.load(BEST_MODEL, map_location=device)

    # Only want convolution layer weights, since fc layer sizes may differ with new SEQ_LEN
    filtered_state_dict = {}
    for k, v in state_dict.items():
        if not k.startswith("fc"):
            filtered_state_dict[k] = v
    state_dict = filtered_state_dict

    model.load_state_dict(state_dict, strict=False)
    print(f"Loaded convolution weights from {BEST_MODEL}")

    # Freeze convolutional backbone
    frozen_layers = [model.conv1, model.pool1, model.conv2, model.pool2, model.conv3, model.pool3]
    for layer in frozen_layers:
        for param in layer.parameters():
            param.requires_grad = False             # Do not compute gradients during backpropagation

    print("Convolutional layers successfully frozen")

    # Wipe out what fc layers previously learned and reset them to random weights
    nn.init.kaiming_normal_(model.fc1.weight)
    nn.init.zeros_(model.fc1.bias)
    nn.init.kaiming_normal_(model.fc2.weight)
    nn.init.zeros_(model.fc2.bias)

    # Allow parameters to be trained again
    for param in model.fc1.parameters():
        param.requires_grad = True
    for param in model.fc2.parameters():
        param.requires_grad = True

    print("FC layers successfully reinitialized and unfrozen")

    # Confirm trainable parameters
    for name, param in model.named_parameters():
        print(f" {name}: requires_grad={param.requires_grad}")

    # Optimize unfrozen parameters
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)

    # Trainer
    trainer = Train(model=model, train_loader=train_loader, val_loader=validation_loader, optimizer=optimizer, num_epochs=EPOCHS,
                    device=device, exp_name=EXP_NAME)
    
    # Log model graph
    example_input = torch.zeros(1, 4, SEQ_LEN).to(device)
    trainer.writer.add_graph(trainer.model, example_input)

    # Training loop
    for epoch in range(EPOCHS):
        train_loss, train_acc = trainer.train_epoch(epoch)
        val_loss, val_acc = trainer.val_epoch(epoch)
        test_loss, test_acc = trainer.test_model(test_loader)

        # Log test metrics to TensorBoard
        trainer.writer.add_scalar("Loss/train", train_loss, epoch)
        trainer.writer.add_scalar("Loss/val", val_loss, epoch)
        trainer.writer.add_scalar("Loss/test", test_loss, epoch)
        trainer.writer.add_scalar("Acc/test", test_acc, epoch)

        # Save best model (if applicable)
        trainer.save_best_model(test_acc, epoch, exp_name=EXP_NAME)

        # Log Confusion Matrix, recall/precision to TensorBoard
        trainer.plot_confusion_matrix(test_loader, exp_name=EXP_NAME, epoch=epoch)


        # Epoch results
        print(f"Epoch {epoch + 1}/{trainer.num_epochs}:"
              f"Train loss: {train_loss:.4f}, Train acc: {train_acc:.4f} | "
              f"Validation loss: {val_loss:.4f}, Validation acc: {val_acc:.4f} | "
              f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")
                    
    # Training finished
    trainer.writer.close()
    print("Frozen backbone experiment finished")

if __name__ == "__main__":
    main()