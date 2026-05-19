import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm
import os
from pathlib import Path

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DM_STEPS       = 100        # Distillation optimisation steps
DM_LR          = 0.1        # LR for synthetic image optimisation
NUM_NETS       = 5           # Random networks used per DM step
STUDENT_EPOCHS_FULL = 5      # Epochs training on full MNIST
STUDENT_EPOCHS_DIST = 150    # Epochs training on distilled set
LR_FULL        = 1e-3
LR_DIST        = 0.01
BATCH_SIZE     = 64
SEED           = 42
SAVE_DIR       = "."         # Output directory for figures

torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"Device: {DEVICE}")


def get_mnist(num_classes=10):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = torchvision.datasets.MNIST("./data", train=True,  download=True, transform=transform)
    test_ds  = torchvision.datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # Build per-class image tensors for use during distillation
    print("  Loading full training set into memory for distillation ...")
    all_imgs, all_labels = [], []
    for imgs, labels in DataLoader(train_ds, batch_size=2048, shuffle=False, num_workers=2):
        all_imgs.append(imgs)
        all_labels.append(labels)
    all_imgs   = torch.cat(all_imgs)    # (60000, 1, 28, 28)
    all_labels = torch.cat(all_labels)  # (60000,)

    print(num_classes)
    images_by_class = [all_imgs[all_labels == c] for c in range(num_classes)]
    print(f"  Train: {len(train_ds)}  Test: {len(test_ds)}")
    return train_loader, test_loader, images_by_class


# ──────────────────────────────────────────────
# 2. MODEL  (3-layer ConvNet — standard in DD literature)
# ──────────────────────────────────────────────
class ConvNet(nn.Module):
    def __init__(self, channel=1, num_classes=10, width=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channel, width,   3, padding=1),
            nn.InstanceNorm2d(width,   affine=True), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(width,   width*2, 3, padding=1),
            nn.InstanceNorm2d(width*2, affine=True), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(width*2, width*4, 3, padding=1),
            nn.InstanceNorm2d(width*4, affine=True), nn.ReLU(), nn.AvgPool2d(2),
        )
        self.classifier = nn.Linear(width * 4 * 3 * 3, num_classes)

    def forward(self, x):
        return self.classifier(self.embed(x))

    def embed(self, x):
        return self.features(x).view(x.size(0), -1)


def get_model(num_classes):
    return ConvNet(num_classes=num_classes).to(DEVICE)


# ──────────────────────────────────────────────
# 3. TRAINING & EVAL HELPERS
# ──────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        correct += (model(imgs).argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return correct / total


def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = F.cross_entropy(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total



def dm_distillation(e, l, total_size, seed, NUM_CLASSES=9, IPC=30):
    _, _, images_by_class = get_mnist(num_classes=NUM_CLASSES)

    syn_images = []
    syn_labels = []
    for c in range(NUM_CLASSES):
        idx     = torch.randperm(len(images_by_class[c]))[:IPC]
        syn_img = images_by_class[c][idx].clone().to(DEVICE).detach().requires_grad_(True)
        syn_images.append(syn_img)
        syn_labels.append(torch.full((IPC,), c, dtype=torch.long, device=DEVICE))

    optimizer_img = torch.optim.SGD(syn_images, lr=DM_LR, momentum=0.5)
    aug = transforms.RandomCrop(28, padding=4)

    losses = []
    for step in tqdm(range(DM_STEPS), desc="  Distilling", ncols=70):
        loss_step = torch.tensor(0., device=DEVICE)

        for _ in range(NUM_NETS):
            # Fresh random ConvNet as feature extractor — no training needed
            net = get_model(num_classes=NUM_CLASSES).eval()
            for p in net.parameters():
                p.requires_grad_(False)

            for c in range(NUM_CLASSES):
                # Real features (random subset)
                idx_r = torch.randperm(len(images_by_class[c]))[:128]
                with torch.no_grad():
                    real_feat = net.embed(images_by_class[c][idx_r].to(DEVICE))  # (128, D)

                # Synthetic features (with augmentation)
                syn_feat  = net.embed(aug(syn_images[c]))                          # (IPC, D)

                # Squared MMD with linear kernel on class means
                diff      = real_feat.mean(0) - syn_feat.mean(0)
                loss_step = loss_step + (diff * diff).sum()

        optimizer_img.zero_grad()
        loss_step.backward()
        optimizer_img.step()

        # Clamp pixel values to normalised range
        with torch.no_grad():
            for s in syn_images:
                s.clamp_(-3.0, 3.0)

        losses.append(loss_step.item() / NUM_NETS)

    syn_x = torch.cat([s.detach().cpu() for s in syn_images])  # (100, 1, 28, 28)
    syn_y = torch.cat(syn_labels).cpu()
    print(f"\n  Distilled dataset ready: {syn_x.shape[0]} images")

    return syn_x, syn_y, losses



def dist_selection(embeddings, labels,total_size, seed, save_path=Path("dataset_reduction_exp/data_indices")): 
    syn_x, syn_y, _ = dm_distillation(embeddings, labels, seed,total_size)
    # saving new dataset so it can be used later
    torch.save(syn_x, save_path / "MNIST_distilled_x.pt")
    torch.save(syn_y, save_path / "MNIST_distilled_y.pt")

    sampled_indices = list(range(len(syn_x)))
    np.random.default_rng(seed).shuffle(sampled_indices)
    return sampled_indices