# custom_dataloader.py
# Provides PyTorch Dataset for DNA sequences

from paths import resolve_path

import torch
from torch.utils.data import Dataset

def read_sequences(file):
    file = resolve_path(file)

    if not file.is_file():
        raise FileNotFoundError(f"FASTA file not found: {file}")

    sequences = []
    current_seq = ""

    with file.open("r") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue
            
            if line.startswith(">"):
                if current_seq:
                    sequences.append(current_seq.upper())
                    current_seq = ""

            else:
                current_seq += line

        if current_seq:
            sequences.append(current_seq.upper())

    return sequences

# Read sequences from positive and negative files, combines them, and creates corresponding labels
def create_labels_and_sequences(pos_file, neg_file=None):
    pos_seqs = read_sequences(pos_file)

    if neg_file is not None:
        neg_seqs = read_sequences(neg_file)
    else:
        neg_seqs = []

    all_seqs = pos_seqs + neg_seqs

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

    def __init__(self, pos_file, neg_file=None):
        self.sequences, self.labels = create_labels_and_sequences(pos_file, neg_file)
        self.labels = torch.tensor(self.labels, dtype=torch.float32)

        # Use one-hot encoding on nucleotides
        self.encoded_sequences = []

        for seq in self.sequences:
            oneshot_encoding = []
            for base in seq:
                tensor = self.encoding_map.get(base, self.encoding_map['N'])
                oneshot_encoding.append(tensor)

            encoding_seq = torch.stack(oneshot_encoding, dim=1)
            self.encoded_sequences.append(encoding_seq)


    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.encoded_sequences[idx]
        label = self.labels[idx]

        return seq, label
