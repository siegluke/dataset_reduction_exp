import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


@torch.no_grad()
def evaluate_gaussian_noise(
    model,
    loader,
    device,
    noise_levels,
    noise_seeds=(0, 1, 2, 3, 4),
    clamp=(-3.0, 3.0),
):
    model.eval()
    rows = []
    for noise_level in noise_levels:
        for noise_seed in noise_seeds:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(noise_seed))
            correct = 0
            total = 0
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)
                noise = torch.randn(
                    images.shape,
                    generator=generator,
                    device=device,
                    dtype=images.dtype,
                ) * float(noise_level)
                noisy = torch.clamp(images + noise, clamp[0], clamp[1])
                logits = model(noisy)
                correct += int((logits.argmax(1) == labels).sum().item())
                total += int(labels.numel())
            rows.append(
                {
                    "noise_level": float(noise_level),
                    "noise_seed": int(noise_seed),
                    "accuracy": correct / max(total, 1),
                    "n_samples": int(total),
                }
            )
    return rows


@torch.no_grad()
def low_margin_subset(model, dataset, device, fraction=0.10, min_samples=100, batch_size=256):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    margins = []
    for images, _labels in loader:
        images = images.to(device)
        probs = F.softmax(model(images), dim=1)
        top2 = torch.topk(probs, 2, dim=1).values
        margins.append((top2[:, 0] - top2[:, 1]).cpu().numpy())
    margins = np.concatenate(margins)
    count = min(len(dataset), max(int(np.ceil(len(dataset) * fraction)), int(min_samples)))
    indices = np.argsort(margins)[:count]
    return Subset(dataset, indices.tolist()), margins[indices]


def aggregate_noise_rows(rows, group_keys):
    if not rows:
        return []
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        grouped.setdefault(key, []).append(float(row["accuracy"]))
    out = []
    for key, values in grouped.items():
        out_row = {name: value for name, value in zip(group_keys, key)}
        out_row["accuracy_mean"] = float(np.mean(values))
        out_row["accuracy_std"] = float(np.std(values))
        out_row["n_noise_seeds"] = int(len(values))
        out.append(out_row)
    return out
