import numpy as np

from .common import class_balanced_counts


def random_selection(labels, total_size, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for cls, count in class_balanced_counts(labels, total_size).items():
        cls_indices = np.where(labels == cls)[0]
        selected.extend(rng.choice(cls_indices, size=count, replace=False).tolist())
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)
