import numpy as np

from .common import class_balanced_counts
from .coreset import coreset_selection
from .lsh import lsh_selection


def hybrid_2_selection(embeddings, labels, total_size, seed):
    """Select a class-balanced random mix from full coreset and LSH subsets."""
    rng = np.random.default_rng(seed)
    coreset_indices = coreset_selection(embeddings, labels, total_size, seed)
    lsh_indices = lsh_selection(embeddings, labels, total_size, seed)

    selected = []
    for cls, count in class_balanced_counts(labels, total_size).items():
        cls_indices = np.where(labels == cls)[0]
        coreset_cls = coreset_indices[labels[coreset_indices] == cls]
        lsh_cls = lsh_indices[labels[lsh_indices] == cls]
        candidate_pool = np.union1d(coreset_cls, lsh_cls)

        if len(candidate_pool) >= count:
            selected.extend(rng.choice(candidate_pool, size=count, replace=False).tolist())
            continue

        remaining = np.setdiff1d(cls_indices, candidate_pool, assume_unique=False)
        fill = rng.choice(remaining, size=count - len(candidate_pool), replace=False)
        selected.extend(candidate_pool.tolist() + fill.tolist())

    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)
