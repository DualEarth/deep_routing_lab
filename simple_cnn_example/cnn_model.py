# cnn_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import image_size, hidden_size, kernel_size


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.hs = hidden_size
        self.image_size = image_size
        self.kernel_size = kernel_size
        self.conv1 = nn.Conv2d(1, self.hs, kernel_size=self.kernel_size)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(self.hs, self.hs, kernel_size=self.kernel_size)

        conv1_size = self.image_size - self.kernel_size + 1
        pooled_size = conv1_size // 2
        conv2_size = pooled_size - self.kernel_size + 1
        if conv2_size < 1:
            raise ValueError(
                "image_size is too small for two valid convolutions and pooling"
            )
        encoded_features = self.hs * conv2_size**2
        self.fc1 = nn.Linear(2 * encoded_features, self.hs)
        self.fc2 = nn.Linear(self.hs, self.image_size * self.image_size)

    def _encode(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        return torch.flatten(F.relu(self.conv2(x)), 1)

    def forward(self, x1, x2):
        encoded = torch.cat((self._encode(x1), self._encode(x2)), dim=1)
        output = self.fc2(F.relu(self.fc1(encoded)))
        return output.reshape(-1, 1, self.image_size, self.image_size)
