import numpy as np
from scipy.spatial.distance import cdist
from sklearn.random_projection import GaussianRandomProjection
from tqdm import tqdm

from .common import class_balanced_counts


def k_center_greedy(x, count, seed):
    """Readable k-center greedy implementation for class-wise coresets."""
    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, len(x)))
    selected = [first]
    min_dist = cdist(x, x[[first]], metric="sqeuclidean").reshape(-1)
    min_dist[first] = 0.0
    for _ in tqdm(range(1, count), desc="k-center", leave=False):
        next_idx = int(np.argmax(min_dist))
        selected.append(next_idx)
        new_dist = cdist(x, x[[next_idx]], metric="sqeuclidean").reshape(-1)
        min_dist = np.minimum(min_dist, new_dist)
        min_dist[selected] = 0.0
    return np.asarray(selected, dtype=np.int64)


def _deepcore_kcenter_selection(embeddings, labels, total_size, seed):
    try:
        import torch
        from deepcore.methods.kcentergreedy import k_center_greedy
        from deepcore.methods.methods_utils import euclidean_dist
    except Exception:
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    selected = []
    for cls, count in class_balanced_counts(labels, total_size).items():
        cls_indices = np.where(labels == cls)[0]
        local = k_center_greedy(
            embeddings[cls_indices],
            budget=count,
            metric=euclidean_dist,
            device=device,
            random_seed=seed + int(cls),
            index=cls_indices,
            already_selected=[],
            print_freq=max(count // 10, 1_000),
        )
        selected.extend(np.asarray(local, dtype=np.int64).tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)


def coreset_selection(
    embeddings,
    labels,
    total_size,
    seed,
    projection_dim=128,
    require_external=False,
):
    """Class-balanced coreset selection, using DeepCore if available."""
    selected = _deepcore_kcenter_selection(embeddings, labels, total_size, seed)
    if selected is not None:
        return selected
    if require_external:
        raise ImportError(
            "DeepCore is not available on PYTHONPATH. Clone PatrickZH/DeepCore "
            "and add it to PYTHONPATH, or run without --require_external_selection."
        )

    projector = GaussianRandomProjection(n_components=projection_dim, random_state=seed)
    reduced = projector.fit_transform(embeddings).astype(np.float32)
    selected = []
    for cls, count in class_balanced_counts(labels, total_size).items():
        cls_indices = np.where(labels == cls)[0]
        local_selected = k_center_greedy(reduced[cls_indices], count, seed + int(cls))
        selected.extend(cls_indices[local_selected].tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)
