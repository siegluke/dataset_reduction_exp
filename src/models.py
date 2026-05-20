import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

FEATURE_LAYERS = ["conv1", "conv2", "conv3", "embedding"]

class CIFAR10CNN(nn.Module):
    def __init__(self, in_channels=3):
        super(CIFAR10CNN, self).__init__()
        
        # Block 1: Input 32x32x3 -> Output 16x16x32
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Block 2: Input 16x16x32 -> Output 8x8x64
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Block 3: Input 8x8x64 -> Output 4x4x128
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        mult = 3 if in_channels == 1 else 4
        # Fully Connected Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.4), 
            nn.Linear(128 * mult * mult, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 10)  # 10 target classes
        )

    def forward(self, x, return_features=False):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return (x, {}) if return_features else x

class ThreeLayerCNN(nn.Module):
    """Small CIFAR-10 CNN with three convolutional blocks."""

    def __init__(self, num_classes=10, in_channels=3, dropout=0.25):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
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


def build_model(num_classes=10, in_channels=3):
    return CIFAR10CNN(in_channels=in_channels)
    # return ThreeLayerCNN(num_classes=num_classes, in_channels=in_channels)
