import torch
import torch.nn as nn
import torch.nn.functional as F


FEATURE_LAYERS = ["conv1", "conv2", "conv3", "embedding"]


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class CIFARResNet(nn.Module):
    """ResNet for small image datasets."""

    def __init__(self, block=BasicBlock, layers=(2, 2, 2, 2), num_classes=10, in_channels=3):
        super().__init__()
        self.in_channels = 64
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.classifier = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride):
        layers = [block(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x, return_features=False):
        features = {}
        x = self.stem(x)
        x = self.layer1(x)
        features["conv1"] = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
        x = self.layer2(x)
        features["conv2"] = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
        x = self.layer3(x)
        x = self.layer4(x)
        embedding = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
        features["conv3"] = embedding
        features["embedding"] = embedding
        logits = self.classifier(embedding)
        return (logits, features) if return_features else logits


class ThreeLayerCNN(nn.Module):
    """Compact VGG-style CNN for small image datasets."""

    def __init__(self, num_classes=10, dropout=0.35, in_channels=3):
        super().__init__()
        self.conv1 = self._block(in_channels, 64, pool=True, dropout=0.05)
        self.conv2 = self._block(64, 128, pool=True, dropout=0.10)
        self.conv3 = self._block(128, 256, pool=True, dropout=0.15)
        self.conv4 = self._block(256, 256, pool=False, dropout=0.15)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _block(in_channels, out_channels, pool, dropout):
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        return nn.Sequential(*layers)

    def forward(self, x, return_features=False):
        features = {}

        x = self.conv1(x)
        features["conv1"] = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)

        x = self.conv2(x)
        features["conv2"] = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)

        x = self.conv3(x)
        x = self.conv4(x)
        embedding = torch.flatten(self.pool(x), 1)
        features["conv3"] = embedding
        features["embedding"] = embedding

        logits = self.classifier(embedding)
        return (logits, features) if return_features else logits


class TinyCNN(nn.Module):
    """Very small CNN kept for quick smoke tests."""

    def __init__(self, num_classes=10, dropout=0.25, in_channels=3):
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


def build_model(num_classes=10, model_name="resnet18", in_channels=3):
    normalized_name = model_name.lower()
    if normalized_name == "resnet18":
        return CIFARResNet(BasicBlock, layers=(2, 2, 2, 2), num_classes=num_classes, in_channels=in_channels)
    if normalized_name in {"cnn", "deepercnn", "deeper_cnn"}:
        return ThreeLayerCNN(num_classes=num_classes, in_channels=in_channels)
    if normalized_name in {"tiny_cnn", "simplecnn", "simple_cnn"}:
        return TinyCNN(num_classes=num_classes, in_channels=in_channels)
    raise ValueError(f"Unsupported model: {model_name}")
