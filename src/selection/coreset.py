import os
import sys
from pathlib import Path

import numpy as np

from .common import class_balanced_counts


def _ensure_deepcore_on_path():
    candidates = []
    if os.environ.get("DEEPCORE_HOME"):
        candidates.append(Path(os.environ["DEEPCORE_HOME"]))

    experiment_file = Path(__file__).resolve()
    experiment_dir = experiment_file.parents[2]
    git_root = experiment_file.parents[4]
    workspace_root = experiment_file.parents[6]
    for root in (experiment_dir, git_root, workspace_root):
        candidates.append(root / "external" / "DeepCore")
        candidates.append(root / "external" / "deepCore")
        candidates.append(root / "external" / "deepcore")

    for path in candidates:
        if (path / "deepcore").exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
            return path
    return None


def coreset_selection(embeddings, labels, total_size, seed):
    """Select a class-balanced coreset using DeepCore k-center greedy."""
    deepcore_path = _ensure_deepcore_on_path()
    try:
        import torch
        from deepcore.methods.kcentergreedy import k_center_greedy
        from deepcore.methods.methods_utils import euclidean_dist
    except Exception as exc:
        location = f" Found candidate at {deepcore_path}." if deepcore_path else ""
        print(
            "[warning] DeepCore unavailable; using sklearn/numpy k-center fallback for coreset selection."
            f"{location} Original error: {exc}"
        )
        return _fallback_k_center_selection(embeddings, labels, total_size, seed)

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


def _fallback_k_center_selection(embeddings, labels, total_size, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for cls, count in class_balanced_counts(labels, total_size).items():
        cls_indices = np.where(labels == cls)[0]
        if count >= len(cls_indices):
            selected.extend(cls_indices.tolist())
            continue
        x = embeddings[cls_indices].astype(np.float32, copy=False)
        first = int(rng.integers(0, len(cls_indices)))
        local_selected = [first]
        min_dist = ((x - x[first]) ** 2).sum(axis=1)
        while len(local_selected) < count:
            nxt = int(np.argmax(min_dist))
            local_selected.append(nxt)
            min_dist = np.minimum(min_dist, ((x - x[nxt]) ** 2).sum(axis=1))
        selected.extend(cls_indices[np.asarray(local_selected, dtype=np.int64)].tolist())
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)
