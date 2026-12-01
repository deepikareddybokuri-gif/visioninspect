"""
model.py - a compact convolutional neural network (CNN) for defect classification.

Architecture (input: 1 x 64 x 64 grayscale image)

    [Conv 3x3 -> BatchNorm -> ReLU -> MaxPool]  x 3     16 -> 32 -> 64 channels
    Global average pooling                               64 numbers per image
    Dropout(0.3) -> Linear                               one score per class

Why this design?
- Convolutions learn local patterns (edges, lines, blobs): exactly what defects are.
- BatchNorm makes training fast and stable.
- Global average pooling keeps the model small (~25k parameters) and makes it
  less sensitive to *where* the defect is in the image.
"""

import torch
from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class DefectCNN(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(conv_block(1, 16), conv_block(16, 32), conv_block(32, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
