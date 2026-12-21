# 1D CN for DNA sequence classification, based on Alexnet.
import torch
import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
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
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        # Second layer: combines low-level motifs into higher-order patterns
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=kernel_size)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        # Third layer: performs final convolutional feature extraction
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3)
        self.pool3 = nn.MaxPool1d(kernel_size=2)

        # Fourth layer: flattens the convolutional output and passes it through a dense layer
        with torch.no_grad():
            dummy = torch.zeros(1, 4, seq_len)
            dummy = self.pool1(F.relu(self.conv1(dummy)))
            dummy = self.pool2(F.relu(self.conv2(dummy)))
            dummy = self.pool3(F.relu(self.conv3(dummy)))
            
            # flattened_size = out_channels of conv3 * final length
            flattened_size = dummy.shape[1] * dummy.shape[2]


        # 250 neurons in first dense layer
        self.fc1 = nn.Linear(flattened_size, 250)

        # Fifth layer: serves as the output layer with a single neuron
        self.fc2 = nn.Linear(250, 1)

    def forward(self, x):
        # Layer 1
        x = self.pool1(F.relu(self.conv1(x)))

        # Layer 2
        x = self.pool2(F.relu(self.conv2(x)))

        # Layer 3
        x = self.pool3(F.relu(self.conv3(x)))

        # Flatten for dense layers
        x = torch.flatten(x, 1)

        # Layer 4
        x = F.relu(self.fc1(x))

        # Layer 5
        x = torch.sigmoid(self.fc2(x))

        return x