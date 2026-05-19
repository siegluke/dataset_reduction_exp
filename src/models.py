import torch
import torch.nn as nn
import torch.nn.functional as F


FEATURE_LAYERS = ["conv1", "conv2", "conv3", "embedding"]


class ThreeLayerCNN(nn.Module):
    """Small CIFAR-10 CNN with three convolutional blocks."""

    def __init__(self, num_classes=10, dropout=0.25):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x, return_features=False):
        features = {}

        x = self.conv1(x)
        features["conv1"] = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)

        x = self.conv2(x)
        features["conv2"] = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)

        x = self.conv3(x)
        embedding = torch.flatten(x, 1)
        features["conv3"] = embedding
        features["embedding"] = embedding

        logits = self.classifier(self.dropout(embedding))
        return (logits, features) if return_features else logits


def build_model(num_classes=10):
    return ThreeLayerCNN(num_classes=num_classes)
