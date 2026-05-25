import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = SCRIPT_DIR.parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from src.datasets import dataset_targets, get_dataset, normalize_dataset_name, plain_tensor_transform
from src.selection.common import flatten_dataset


def load_yaml(path):
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required for YAML configs. Install pyyaml or pass a parsed config.") from exc
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sample_dataset(dataset, max_samples, seed):
    if len(dataset) <= max_samples:
        return dataset
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=max_samples, replace=False)
    return Subset(dataset, indices.tolist())


def compute_diagnostics(dataset_name, max_samples=5000, silhouette_samples=2000, nearest_neighbor_samples=2000, seed=0):
    dataset_name = normalize_dataset_name(dataset_name)
    dataset = get_dataset(dataset_name, train=True, transform=plain_tensor_transform())
    dataset = sample_dataset(dataset, int(max_samples), seed)
    embeddings, labels = flatten_dataset(dataset, batch_size=512)

    classes, class_counts = np.unique(labels, return_counts=True)
    centroids = np.vstack([embeddings[labels == cls].mean(axis=0) for cls in classes])
    intra_values = []
    for cls, centroid in zip(classes, centroids):
        x_cls = embeddings[labels == cls]
        intra_values.append(float(((x_cls - centroid) ** 2).sum(axis=1).mean()))
    intra_class_variance = float(np.mean(intra_values))

    if len(centroids) > 1:
        centroid_dists = np.sqrt(((centroids[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))
        inter_class_centroid_distance = float(centroid_dists[np.triu_indices(len(centroids), k=1)].mean())
    else:
        inter_class_centroid_distance = 0.0

    outlier_flags = []
    for cls, centroid in zip(classes, centroids):
        x_cls = embeddings[labels == cls]
        distances = np.sqrt(((x_cls - centroid) ** 2).sum(axis=1))
        threshold = distances.mean() + 2.0 * distances.std()
        outlier_flags.extend((distances > threshold).tolist())

    try:
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score
        from sklearn.neighbors import NearestNeighbors

        pca = PCA(random_state=seed)
        pca.fit(embeddings)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        intrinsic_dim = int(np.searchsorted(cumulative, 0.95) + 1)

        if len(embeddings) > silhouette_samples:
            rng = np.random.default_rng(seed)
            sample_idx = rng.choice(len(embeddings), size=int(silhouette_samples), replace=False)
            sil_x, sil_y = embeddings[sample_idx], labels[sample_idx]
        else:
            sil_x, sil_y = embeddings, labels
        silhouette = float(silhouette_score(sil_x, sil_y)) if len(np.unique(sil_y)) > 1 else float("nan")

        if len(embeddings) > nearest_neighbor_samples:
            rng = np.random.default_rng(seed + 17)
            nn_idx = rng.choice(len(embeddings), size=int(nearest_neighbor_samples), replace=False)
            nn_x = embeddings[nn_idx]
        else:
            nn_x = embeddings
        nn = NearestNeighbors(n_neighbors=2)
        nn.fit(nn_x)
        distances, _ = nn.kneighbors(nn_x)
        avg_nn_distance = float(distances[:, 1].mean())
    except Exception as exc:
        print(f"[warning] Some diagnostics require sklearn and were skipped for {dataset_name}: {exc}")
        intrinsic_dim = float("nan")
        silhouette = float("nan")
        avg_nn_distance = float("nan")

    balance = class_counts / class_counts.sum()
    return {
        "dataset": dataset_name,
        "n_samples": int(len(labels)),
        "n_classes": int(len(classes)),
        "intra_class_variance": intra_class_variance,
        "inter_class_centroid_distance": inter_class_centroid_distance,
        "intra_inter_ratio": intra_class_variance / max(inter_class_centroid_distance, 1e-12),
        "silhouette_score": silhouette,
        "intrinsic_dim_pca95": intrinsic_dim,
        "class_balance_min": float(balance.min()),
        "class_balance_max": float(balance.max()),
        "class_balance_std": float(balance.std()),
        "outlier_ratio": float(np.mean(outlier_flags)),
        "avg_nearest_neighbor_distance": avg_nn_distance,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Compute dataset geometry diagnostics for the paper grid.")
    parser.add_argument("--config", type=Path, default=EXPERIMENT_DIR / "configs" / "experiment_grid.yaml")
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_yaml(args.config)
    output_dir = Path(args.output_dir or config.get("output_dir", EXPERIMENT_DIR / "paper_results"))
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "dataset_diagnostics.csv"
    if out_path.exists() and not args.overwrite:
        print(f"Dataset diagnostics already exist: {out_path}")
        return

    diag_config = config.get("diagnostics", {})
    rows = []
    for dataset_name in config["datasets"]:
        print(f"Computing diagnostics for {dataset_name}")
        try:
            rows.append(
                compute_diagnostics(
                    dataset_name,
                    max_samples=diag_config.get("max_samples", 5000),
                    silhouette_samples=diag_config.get("silhouette_samples", 2000),
                    nearest_neighbor_samples=diag_config.get("nearest_neighbor_samples", 2000),
                )
            )
        except Exception as exc:
            print(f"[warning] Skipping diagnostics for {dataset_name}: {exc}")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Saved dataset diagnostics to {out_path}")


if __name__ == "__main__":
    main()
