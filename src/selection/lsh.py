import numpy as np
from scipy.spatial.distance import cdist

from .common import class_balanced_counts


class RandomProjectionLSH:
    """Small random-projection LSH fallback when FAISS is not installed."""

    def __init__(self, n_estimators=8, n_planes=16, random_state=0):
        self.n_estimators = n_estimators
        self.n_planes = n_planes
        self.random_state = random_state
        self.planes = []
        self.bucket_tables = []

    def fit(self, x):
        rng = np.random.default_rng(self.random_state)
        self.x = x
        self.planes = []
        self.bucket_tables = []
        for _ in range(self.n_estimators):
            planes = rng.normal(size=(x.shape[1], self.n_planes)).astype(np.float32)
            hashes = np.packbits((x @ planes > 0).astype(np.int8), axis=1)
            table = {}
            for idx, key in enumerate(map(bytes, hashes)):
                table.setdefault(key, []).append(idx)
            self.planes.append(planes)
            self.bucket_tables.append(table)
        return self

    def representative_candidates(self):
        candidates = []
        seen_buckets = set()
        for table_id, table in enumerate(self.bucket_tables):
            for key, local_indices in table.items():
                bucket_key = (table_id, key)
                if bucket_key in seen_buckets:
                    continue
                seen_buckets.add(bucket_key)
                local = np.asarray(local_indices, dtype=np.int64)
                centroid = self.x[local].mean(axis=0, keepdims=True)
                medoid = local[np.argmin(cdist(self.x[local], centroid))]
                candidates.append(int(medoid))
        return np.unique(np.asarray(candidates, dtype=np.int64))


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
        return None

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


def lsh_selection(
    embeddings,
    labels,
    total_size,
    seed,
    n_planes=16,
    require_external=False,
    lsh_backend="faiss",
):
    """Select class-balanced representatives using FAISS LSH when available."""
    rng = np.random.default_rng(seed)
    selected = []
    for cls, count in class_balanced_counts(labels, total_size).items():
        cls_indices = np.where(labels == cls)[0]
        x = embeddings[cls_indices]

        candidates = None
        if lsh_backend == "faiss":
            candidates = _faiss_lsh_candidates(x, count, n_bits=min(max(n_planes, 8), 12))
        elif lsh_backend != "random_projection":
            raise ValueError(f"Unsupported LSH backend: {lsh_backend}")

        if candidates is None:
            if require_external:
                raise ImportError(
                    "FAISS is not available. Install faiss-cpu or run without "
                    "--require_external_selection to use the local fallback."
                )
            candidates = RandomProjectionLSH(
                n_estimators=8,
                n_planes=n_planes,
                random_state=seed + int(cls),
            ).fit(x).representative_candidates()

        candidates = cls_indices[np.asarray(candidates, dtype=np.int64)]
        if len(candidates) >= count:
            selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
        else:
            remaining = np.setdiff1d(cls_indices, np.asarray(candidates), assume_unique=False)
            fill = rng.choice(remaining, size=count - len(candidates), replace=False).tolist()
            selected.extend(candidates.tolist() + fill)
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)
