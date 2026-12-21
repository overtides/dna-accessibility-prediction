# Based on custom_dataloader.py

# Provides PyTorch Dataset for DNA sequences
# It reads FASTA files, generates labels, and converts to one-hot encoding sequences for CNN input

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

# Reads sequences from FASTA file
def read_sequences(file):
    # List to store sequences
    sequences = []

    # Accumulates the lines of a sequence
    current_seq = ""

    with open(file, "r") as f:
        for line in f:
            # Remove whitespace
            line = line.strip()

            # Skips empty lines
            if not line:
                continue
            
            # Detect headers
            if line.startswith(">"):
                # Adds the current sequence to list
                if current_seq:
                    # Stores sequence in uppercase
                    sequences.append(current_seq.upper())

                    # Resets current_seq to move onto the next one
                    current_seq = ""

                    # Skips header line
                    continue

            # Still part of the sequence line
            else:
                current_seq += line

        # Adds any leftover sequences to list
        if current_seq:
            sequences.append(current_seq.upper())
    
    # Returns list of uppercase sequences
    return sequences

# Read sequences from positive and negative files, combines them, and creates corresponding labels
def create_labels_and_sequences(pos_file, neg_file=None):
    # Reads positive sequences
    pos_seqs = read_sequences(pos_file)

    # Reads negative sequences if provided, otherwise empty list
    if neg_file is not None:
        neg_seqs = read_sequences(neg_file)
    else:
        neg_seqs = []

    # Combine all sequences
    all_seqs = pos_seqs + neg_seqs

    # Labels: 1 for positives, 0 for negatives
    labels = [1] * len(pos_seqs) + [0] * len(neg_seqs)

    return all_seqs, labels

class SequenceDataset(Dataset):
    # One-hot encoding map
    encoding_map = {
        'A': torch.tensor([1, 0, 0, 0], dtype=torch.float32),
        'C': torch.tensor([0, 1, 0, 0], dtype=torch.float32),    
        'G': torch.tensor([0, 0, 1, 0], dtype=torch.float32),
        'T': torch.tensor([0, 0, 0, 1], dtype=torch.float32), 
        # Unknown nucleotide
        'N': torch.tensor([0, 0, 0, 0], dtype=torch.float32)
    }

    # Instantiate Dataset object from FASTA files
    def __init__(self, pos_file, neg_file=None):
        # Loads sequences and creates labels
        self.sequences, self.labels = create_labels_and_sequences(pos_file, neg_file)
        self.labels = torch.tensor(self.labels, dtype=torch.float32)

        # Use one-hot encoding on nucleotides
        self.encoded_sequences = []

        for seq in self.sequences:
            oneshot_encoding = []
            # Iterates over each nucleotide in sequence
            for base in seq:
                # Gets tensor from encoding map, defaulting unknowns to 'N'
                tensor = self.encoding_map.get(base, self.encoding_map['N'])
                oneshot_encoding.append(tensor)

            # Stacks sequence of tensors to list
            encoding_seq = torch.stack(oneshot_encoding, dim=1)
            self.encoded_sequences.append(encoding_seq)


    # Returns the total number of samples in the dataset
    def __len__(self):
        return len(self.sequences)

    # When a model ask for data this will fetch the sample and label at the given index
    def __getitem__(self, idx):
        # Gets the raw sequence and label
        seq = self.encoded_sequences[idx]
        label = self.labels[idx]

        return seq, label
