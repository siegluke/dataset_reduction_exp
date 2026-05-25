import numpy as np
from scipy.spatial.distance import cdist

from .common import class_balanced_counts


def _balanced_bucket_take(bucket_sizes, total_count):
    raw = bucket_sizes / bucket_sizes.sum() * total_count
    take = np.floor(raw).astype(int)
    take = np.minimum(take, bucket_sizes)
    remainder = total_count - int(take.sum())

    for idx in np.argsort(-(raw - np.floor(raw))):
        if remainder <= 0:
            break
        room = bucket_sizes[idx] - take[idx]
        if room <= 0:
            continue
        add = min(room, remainder)
        take[idx] += add
        remainder -= add

    if remainder < 0:
        for idx in np.argsort(raw - np.floor(raw)):
            if remainder == 0:
                break
            remove = min(take[idx], -remainder)
            take[idx] -= remove
            remainder += remove
    return take


def _faiss_lsh_candidates(x, count, n_bits=10):
    try:
        import faiss
    except ImportError:
        return _sklearn_lsh_candidates(x, count, n_bits=n_bits)

    x = np.ascontiguousarray(x.astype(np.float32))
    index = faiss.IndexLSH(x.shape[1], n_bits)
    codes = index.sa_encode(x)
    _, inverse = np.unique(codes, axis=0, return_inverse=True)

    bucket_ids = np.unique(inverse)
    bucket_sizes = np.asarray([(inverse == bucket).sum() for bucket in bucket_ids])
    take_per_bucket = _balanced_bucket_take(bucket_sizes, count)

    selected = []
    for bucket, take in zip(bucket_ids, take_per_bucket):
        if take <= 0:
            continue
        local = np.where(inverse == bucket)[0]
        centroid = x[local].mean(axis=0, keepdims=True)
        distances = cdist(x[local], centroid, metric="sqeuclidean").reshape(-1)
        selected.extend(local[np.argsort(distances)[:take]].tolist())
    return np.asarray(selected, dtype=np.int64)


def _sklearn_lsh_candidates(x, count, n_bits=10):
    """Fallback LSH-style bucketing using sklearn random projections."""
    from sklearn.random_projection import GaussianRandomProjection

    x = np.asarray(x, dtype=np.float32)
    n_components = min(max(1, int(n_bits)), x.shape[1])
    projector = GaussianRandomProjection(n_components=n_components, random_state=0)
    projected = projector.fit_transform(x)
    codes = projected >= 0.0
    _, inverse = np.unique(codes, axis=0, return_inverse=True)

    bucket_ids = np.unique(inverse)
    bucket_sizes = np.asarray([(inverse == bucket).sum() for bucket in bucket_ids])
    take_per_bucket = _balanced_bucket_take(bucket_sizes, count)

    selected = []
    for bucket, take in zip(bucket_ids, take_per_bucket):
        if take <= 0:
            continue
        local = np.where(inverse == bucket)[0]
        centroid = x[local].mean(axis=0, keepdims=True)
        distances = cdist(x[local], centroid, metric="sqeuclidean").reshape(-1)
        selected.extend(local[np.argsort(distances)[:take]].tolist())
    return np.asarray(selected, dtype=np.int64)


def lsh_selection(embeddings, labels, total_size, seed, n_planes=16):
    """Select class-balanced representatives using FAISS IndexLSH."""
    rng = np.random.default_rng(seed)
    selected = []
    for cls, count in class_balanced_counts(labels, total_size).items():
        cls_indices = np.where(labels == cls)[0]
        x = embeddings[cls_indices]
        candidates = _faiss_lsh_candidates(x, count, n_bits=min(max(n_planes, 8), 12))
        candidates = cls_indices[np.asarray(candidates, dtype=np.int64)]

        if len(candidates) >= count:
            selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
        else:
            remaining = np.setdiff1d(cls_indices, np.asarray(candidates), assume_unique=False)
            fill = rng.choice(remaining, size=count - len(candidates), replace=False).tolist()
            selected.extend(candidates.tolist() + fill)
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)
