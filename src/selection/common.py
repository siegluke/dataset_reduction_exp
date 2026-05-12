import numpy as np
from tqdm import tqdm


def flatten_dataset(dataset, batch_size=512, num_workers=0):
    """Return flattened image embeddings and labels using the dataset transform."""
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    xs, ys = [], []
    for images, labels in tqdm(loader, desc="Extract flattened embeddings"):
        xs.append(images.view(images.size(0), -1).numpy())
        ys.append(labels.numpy())
    embeddings = np.concatenate(xs).astype(np.float32)
    labels = np.concatenate(ys).astype(np.int64)
    embeddings = (embeddings - embeddings.mean(axis=0)) / (embeddings.std(axis=0) + 1e-6)
    return embeddings, labels


def class_balanced_counts(labels, total_size):
    counts = {}
    for cls in np.unique(labels):
        cls_count = int(np.sum(labels == cls))
        counts[int(cls)] = max(1, int(round(total_size * cls_count / len(labels))))
    diff = total_size - sum(counts.values())
    classes = list(counts)
    i = 0
    while diff != 0:
        cls = classes[i % len(classes)]
        if diff > 0:
            counts[cls] += 1
            diff -= 1
        elif counts[cls] > 1:
            counts[cls] -= 1
            diff += 1
        i += 1
    return counts
