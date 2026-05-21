import os
import sys
from pathlib import Path

import numpy as np

from .common import class_balanced_counts
from .lsh import _faiss_lsh_candidates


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


def hybrid_coreset_lsh_selection(
    embeddings,
    labels,
    total_size,
    seed,
    candidate_multiplier=3,
    n_planes=16,
):
    """Select class-balanced samples with LSH preselection followed by k-center."""
    deepcore_path = _ensure_deepcore_on_path()
    try:
        import torch
        from deepcore.methods.kcentergreedy import k_center_greedy
        from deepcore.methods.methods_utils import euclidean_dist
    except Exception as exc:
        location = f" Found candidate at {deepcore_path}." if deepcore_path else ""
        raise ImportError(
            "DeepCore is required for hybrid_coreset_lsh selection. Clone PatrickZH/DeepCore "
            "under external/DeepCore or set DEEPCORE_HOME to its path."
            f"{location} Original error: {exc}"
        ) from exc

    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    selected = []

    for cls, count in class_balanced_counts(labels, total_size).items():
        cls_indices = np.where(labels == cls)[0]
        candidate_count = min(len(cls_indices), max(count, int(round(count * candidate_multiplier))))
        x = embeddings[cls_indices]
        local_candidates = _faiss_lsh_candidates(
            x,
            candidate_count,
            n_bits=min(max(n_planes, 8), 12),
        )
        candidates = cls_indices[np.asarray(local_candidates, dtype=np.int64)]

        if len(candidates) < candidate_count:
            remaining = np.setdiff1d(cls_indices, candidates, assume_unique=False)
            fill = rng.choice(
                remaining,
                size=candidate_count - len(candidates),
                replace=False,
            )
            candidates = np.concatenate([candidates, fill])

        local = k_center_greedy(
            embeddings[candidates],
            budget=count,
            metric=euclidean_dist,
            device=device,
            random_seed=seed + int(cls),
            index=candidates,
            already_selected=[],
            print_freq=max(count // 10, 1_000),
        )
        selected.extend(np.asarray(local, dtype=np.int64).tolist())

    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)
