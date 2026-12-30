# model.py 
# 1D CNN for DNA sequence classification.

import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Net(nn.Module):
    def __init__(self, seq_len,kernel_size):
        super().__init__()
        self.seq_len = seq_len
        self.kernel_size = kernel_size
        
        # First layer: extracts low-level sequence motifs
        self.conv1 = nn.Conv1d(in_channels=4, out_channels=16, kernel_size=kernel_size)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        # Second layer: combines low-level motifs into higher-order patterns
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=kernel_size)
        self.bn2 = nn.BatchNorm1d(32)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        # Third layer: performs final convolutional feature extraction
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3)
        self.bn3 = nn.BatchNorm1d(64)
        self.pool3 = nn.MaxPool1d(kernel_size=2)

        # Reduce sequence dimension instead of flattening
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Classifier
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))

        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        x = self.pool3(F.relu(self.bn3(self.conv3(x))))

        x = self.global_pool(x)
        x = torch.flatten(x, 1)

        x = self.dropout(x)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        x = self.fc2(x)

        return x