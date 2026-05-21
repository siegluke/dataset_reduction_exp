import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.random_projection import GaussianRandomProjection
from tqdm import tqdm

from .common import class_balanced_counts


def _nearest_to_centers(x, centers, count):
    distances = cdist(x, centers, metric="sqeuclidean")
    cluster_ids = distances.argmin(axis=1)
    cluster_sizes = np.bincount(cluster_ids, minlength=len(centers))
    raw_take = cluster_sizes / max(cluster_sizes.sum(), 1) * count
    take_per_cluster = np.floor(raw_take).astype(int)
    take_per_cluster = np.minimum(take_per_cluster, cluster_sizes)

    remainder = count - int(take_per_cluster.sum())
    for cluster_id in np.argsort(-(raw_take - take_per_cluster)):
        if remainder <= 0:
            break
        room = cluster_sizes[cluster_id] - take_per_cluster[cluster_id]
        if room <= 0:
            continue
        add = min(int(room), remainder)
        take_per_cluster[cluster_id] += add
        remainder -= add

    selected = []
    for cluster_id, take in enumerate(take_per_cluster):
        if take <= 0:
            continue
        local = np.where(cluster_ids == cluster_id)[0]
        local_distances = distances[local, cluster_id]
        selected.extend(local[np.argsort(local_distances)[:take]].tolist())

    if len(selected) < count:
        min_distances = distances.min(axis=1)
        for candidate in np.argsort(min_distances):
            if int(candidate) in selected:
                continue
            selected.append(int(candidate))
            if len(selected) == count:
                break
    return np.asarray(selected[:count], dtype=np.int64)


def _cluster_count(sample_count, target_count):
    if target_count >= sample_count:
        return sample_count
    return min(target_count, max(16, min(64, sample_count // 8)))


def _project_for_clustering(x, seed, n_components=64):
    if x.shape[1] <= n_components:
        return x
    projector = GaussianRandomProjection(n_components=n_components, random_state=seed)
    return projector.fit_transform(x).astype(np.float32, copy=False)


def coreset_kmean_selection(embeddings, labels, total_size, seed):
    """Select a class-balanced coreset by taking samples nearest to k-means centers."""
    rng = np.random.default_rng(seed)
    selected = []
    counts = class_balanced_counts(labels, total_size)
    for cls, count in tqdm(counts.items(), desc="K-means coreset by class"):
        cls_indices = np.where(labels == cls)[0]
        if count >= len(cls_indices):
            selected.extend(cls_indices.tolist())
            continue

        x = embeddings[cls_indices].astype(np.float32, copy=False)
        x_cluster = _project_for_clustering(x, seed + int(cls))
        n_clusters = _cluster_count(len(cls_indices), count)
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=seed + int(cls),
            batch_size=max(256, min(1024, len(cls_indices))),
            n_init=1,
            max_iter=20,
            max_no_improvement=5,
            reassignment_ratio=0.01,
        )
        kmeans.fit(x_cluster)
        local_selected = _nearest_to_centers(x_cluster, kmeans.cluster_centers_, count)
        selected.extend(cls_indices[local_selected].tolist())

    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)
