import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = SCRIPT_DIR.parent
PROJECT_DIR = EXPERIMENT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from src.datasets import (
    dataset_info,
    dataset_targets,
    eval_transform,
    get_dataset,
    make_loader,
    normalize_dataset_name,
    plain_tensor_transform,
    train_transform,
)
from src.metrics import (
    accuracy_from_logits,
    collect_logits_and_features,
    confidence_from_logits,
    expected_calibration_error,
)
from src.models import build_model
from src.robustness import aggregate_noise_rows, evaluate_gaussian_noise, low_margin_subset
from src.selection.common import flatten_dataset
from src.selection.coreset import coreset_selection
from src.selection.grand import grand_selection
from src.selection.hybrid_2 import hybrid_2_selection
from src.selection.lsh import lsh_selection
from src.selection.random import random_selection
from src.utils import ensure_dir, run_id, set_seed


REDUCTION_METHODS = {"random", "lsh", "coreset", "hybrid_2", "grand"}


def load_yaml(path):
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required for scripts/run_grid.py. Install pyyaml.") from exc
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_config_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_DIR / path


def csv_run_mask(df, keys):
    mask = np.ones(len(df), dtype=bool)
    for key, value in keys.items():
        if key not in df.columns:
            return np.zeros(len(df), dtype=bool)
        if key == "reduction_ratio":
            mask &= np.isclose(df[key].astype(float), float(value))
        elif key == "seed":
            mask &= df[key].astype(int) == int(value)
        else:
            mask &= df[key].astype(str) == str(value)
    return mask


def csv_matching_rows(path, keys):
    if not Path(path).exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame()
    return df.loc[csv_run_mask(df, keys)]


def upsert_csv(path, rows, keys):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_rows = pd.DataFrame(rows)
    if path.exists():
        existing = pd.read_csv(path)
        if not existing.empty:
            existing = existing.loc[~csv_run_mask(existing, keys)]
        frame = pd.concat([existing, new_rows], ignore_index=True)
    else:
        frame = new_rows
    frame.to_csv(path, index=False)


def has_complete_noise_results(path, keys, noise_levels):
    rows = csv_matching_rows(path, keys)
    if rows.empty or "aggregation" not in rows.columns or "noise_level" not in rows.columns:
        return False
    mean_rows = rows.loc[rows["aggregation"].astype(str) == "mean"]
    if mean_rows.empty:
        return False
    found_levels = {round(float(level), 8) for level in mean_rows["noise_level"].dropna()}
    expected_levels = {round(float(level), 8) for level in noise_levels}
    return expected_levels.issubset(found_levels)


def existing_checkpoint(main_rows, output_dir, dataset_name, model_name, method, ratio, seed):
    candidates = []
    if not main_rows.empty and "checkpoint" in main_rows.columns:
        candidates.extend(str(path) for path in main_rows["checkpoint"].dropna())
    candidates.append(str(checkpoint_path(output_dir, dataset_name, model_name, method, ratio, seed)))
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
        if not path.is_absolute():
            output_relative = Path(output_dir).parent / path
            if output_relative.exists():
                return output_relative
    return None


def run_complete(config, output_dir, dataset_name, model_name, method, ratio, seed):
    main_path = Path(output_dir) / "main_results.csv"
    run_keys = {
        "dataset": dataset_name,
        "model": model_name,
        "method": method,
        "reduction_ratio": float(ratio),
        "seed": int(seed),
    }
    main_rows = csv_matching_rows(main_path, run_keys)
    if main_rows.empty:
        return False
    if existing_checkpoint(main_rows, output_dir, dataset_name, model_name, method, ratio, seed) is None:
        return False
    noise_levels = config.get("robustness", {}).get("noise_levels", [0.0, 0.05, 0.10, 0.20, 0.30, 0.50])
    return (
        has_complete_noise_results(Path(output_dir) / "robustness_results.csv", run_keys, noise_levels)
        and has_complete_noise_results(Path(output_dir) / "boundary_robustness_results.csv", run_keys, noise_levels)
    )

def checkpoint_path(output_dir, dataset_name, model_name, method, ratio, seed):
    rid = run_id(method, ratio, seed, model_name=model_name, dataset_name=dataset_name)
    return Path(output_dir) / "models" / dataset_name / model_name / f"{rid}.pt"


def indices_path(index_dir, dataset_name, method, ratio, seed):
    rid = run_id(method, ratio, seed, dataset_name=dataset_name)
    return Path(index_dir) / f"indices_{rid}.npy"


def filter_indices_by_holdout(targets, heldout_class):
    indices = np.arange(len(targets), dtype=np.int64)
    if heldout_class is None:
        return indices
    return indices[targets != int(heldout_class)]


def class_counts_json(indices, targets):
    values, counts = np.unique(np.asarray(targets)[np.asarray(indices)], return_counts=True)
    return json.dumps({str(int(label)): int(count) for label, count in zip(values, counts)}, sort_keys=True)


def select_or_load_indices(dataset_name, method, ratio, seed, index_dir, selection_config, heldout_class=None, overwrite=False):
    raw_dataset = get_dataset(dataset_name, train=True, transform=plain_tensor_transform())
    raw_targets = dataset_targets(raw_dataset)
    candidate_indices = filter_indices_by_holdout(raw_targets, heldout_class)
    if method == "full":
        return candidate_indices

    path = indices_path(index_dir, dataset_name, method, ratio, seed)
    if path.exists() and not overwrite:
        return np.load(path)

    selection_dataset = Subset(raw_dataset, candidate_indices.tolist())
    total_size = int(round(len(selection_dataset) * float(ratio)))
    embeddings, labels = flatten_dataset(
        selection_dataset,
        batch_size=int(selection_config.get("batch_size", 512)),
    )
    if method == "random":
        local = random_selection(labels, total_size, seed)
    elif method == "lsh":
        local = lsh_selection(embeddings, labels, total_size, seed)
    elif method == "coreset":
        local = coreset_selection(embeddings, labels, total_size, seed)
    elif method == "hybrid_2":
        local = hybrid_2_selection(embeddings, labels, total_size, seed)
    elif method == "grand":
        local = grand_selection(
            selection_dataset,
            labels,
            total_size,
            seed,
            dataset_name=dataset_name,
            batch_size=int(selection_config.get("batch_size", 512)),
            epochs=int(selection_config.get("grand_epochs", 5)),
            repeat=int(selection_config.get("grand_repeat", 1)),
        )
    else:
        raise ValueError(f"Unsupported method: {method}")

    selected = candidate_indices[np.asarray(local, dtype=np.int64)]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, selected)
    pd.DataFrame({"index": selected, "label": raw_targets[selected]}).to_csv(path.with_suffix(".csv"), index=False)
    return selected


def make_datasets(dataset_name, selected_indices, heldout_class=None):
    train_raw = get_dataset(dataset_name, train=True, transform=train_transform(dataset_name))
    test_raw = get_dataset(dataset_name, train=False, transform=eval_transform(dataset_name))
    train_dataset = Subset(train_raw, np.asarray(selected_indices, dtype=np.int64).tolist())
    test_targets = dataset_targets(test_raw)
    test_indices = filter_indices_by_holdout(test_targets, heldout_class)
    test_dataset = Subset(test_raw, test_indices.tolist())
    return train_dataset, test_dataset


def train_model(model, train_loader, device, epochs, lr):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=float(lr), momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(epochs))
    start = time.perf_counter()
    final_train_accuracy = 0.0
    for _epoch in range(int(epochs)):
        model.train()
        correct = 0
        total = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(1) == labels).sum().item())
            total += int(labels.numel())
        final_train_accuracy = correct / max(total, 1)
        scheduler.step()
    return final_train_accuracy, time.perf_counter() - start


def model_feature_diagnostics(embeddings, labels, seed):
    if embeddings is None or len(embeddings) < 2:
        return {"feature_separability": float("nan"), "feature_rank_pca95": float("nan")}
    try:
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score

        sample_count = min(2000, len(embeddings))
        if sample_count < len(embeddings):
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(embeddings), size=sample_count, replace=False)
            x, y = embeddings[idx], labels[idx]
        else:
            x, y = embeddings, labels
        separability = float(silhouette_score(x, y)) if len(np.unique(y)) > 1 else float("nan")
        pca = PCA(random_state=seed).fit(embeddings)
        rank = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95) + 1)
        return {"feature_separability": separability, "feature_rank_pca95": rank}
    except Exception as exc:
        print(f"[warning] Feature diagnostics skipped: {exc}")
        return {"feature_separability": float("nan"), "feature_rank_pca95": float("nan")}


def run_one(config, dataset_name, model_name, method, ratio, seed, args):
    dataset_name = normalize_dataset_name(dataset_name)
    info = dataset_info(dataset_name)
    heldout_class = config.get("training", {}).get("ood_holdout_class")
    output_dir = ensure_dir(args.output_dir or resolve_config_path(config["output_dir"]))
    index_dir = ensure_dir(args.index_dir or resolve_config_path(config["index_dir"]))
    main_path = Path(output_dir) / "main_results.csv"
    run_keys = {
        "dataset": dataset_name,
        "model": model_name,
        "method": method,
        "reduction_ratio": float(ratio),
        "seed": int(seed),
    }
    main_rows = csv_matching_rows(main_path, run_keys)
    if not args.overwrite and run_complete(config, output_dir, dataset_name, model_name, method, ratio, seed):
        print(f"[skip] Completed run: {run_keys}")
        return
    if not args.overwrite and not main_rows.empty:
        print(f"[resume] Incomplete run found, recomputing missing outputs: {run_keys}")

    print(f"[run] dataset={dataset_name} model={model_name} method={method} ratio={ratio} seed={seed}")
    set_seed(int(seed))
    try:
        raw_dataset = get_dataset(dataset_name, train=True, transform=plain_tensor_transform())
    except Exception as exc:
        print(f"[warning] Skipping dataset={dataset_name}; dataset is unavailable: {exc}")
        return
    raw_targets = dataset_targets(raw_dataset)
    try:
        selected_indices = select_or_load_indices(
            dataset_name,
            method,
            ratio,
            int(seed),
            index_dir,
            config.get("selection", {}),
            heldout_class=heldout_class,
            overwrite=args.overwrite_indices,
        )
    except Exception as exc:
        print(f"[warning] Selection failed for {run_keys}: {exc}")
        return

    train_dataset, test_dataset = make_datasets(dataset_name, selected_indices, heldout_class=heldout_class)
    training = config.get("training", {})
    batch_size = int(training.get("batch_size", 128))
    train_loader = make_loader(train_dataset, batch_size, shuffle=True, seed=int(seed), num_workers=int(training.get("num_workers", 2)))
    test_loader = make_loader(test_dataset, batch_size, shuffle=False, seed=int(seed), num_workers=int(training.get("num_workers", 2)))
    num_classes = len(info["classes"]) - (1 if heldout_class is not None else 0)

    try:
        model = build_model(num_classes=num_classes, model_name=model_name, in_channels=info["channels"]).to(args.device)
    except Exception as exc:
        print(f"[warning] Skipping model={model_name} for dataset={dataset_name}: {exc}")
        return

    ckpt = checkpoint_path(output_dir, dataset_name, model_name, method, ratio, seed)
    cached_ckpt = None if args.overwrite else existing_checkpoint(main_rows, output_dir, dataset_name, model_name, method, ratio, seed)
    if cached_ckpt is not None:
        model = torch.load(cached_ckpt, weights_only=False, map_location=args.device).to(args.device)
        training_time = float("nan")
        final_train_accuracy = float("nan")
        print(f"[cache] Loaded model {cached_ckpt}")
    else:
        final_train_accuracy, training_time = train_model(
            model,
            train_loader,
            args.device,
            epochs=int(training.get("epochs", 10)),
            lr=float(training.get("lr", 0.1)),
        )
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model, ckpt)

    logits, labels, features = collect_logits_and_features(model, test_loader, args.device, feature_layers=["embedding"])
    test_accuracy = accuracy_from_logits(logits, labels)
    mean_confidence = float(confidence_from_logits(logits).mean())
    ece, _ = expected_calibration_error(logits, labels)
    feature_diag = model_feature_diagnostics(features.get("embedding"), labels, int(seed))
    n_params = int(sum(p.numel() for p in model.parameters()))

    row = {
        **run_keys,
        "n_train_samples": int(len(train_dataset)),
        "selected_samples_per_class": class_counts_json(selected_indices, raw_targets),
        "accuracy": test_accuracy,
        "mean_confidence": mean_confidence,
        "ece": ece,
        "training_time_sec": training_time,
        "num_parameters": n_params,
        "final_train_accuracy": final_train_accuracy,
        "final_test_accuracy": test_accuracy,
        **feature_diag,
        "checkpoint": str(ckpt),
    }

    robustness = config.get("robustness", {})
    noise_levels = robustness.get("noise_levels", [0.0, 0.05, 0.10, 0.20, 0.30, 0.50])
    noise_seeds = robustness.get("noise_seeds", [0, 1, 2, 3, 4])
    robust_rows = evaluate_gaussian_noise(model, test_loader, args.device, noise_levels, noise_seeds)
    for r in robust_rows:
        r.update(run_keys)
        r["aggregation"] = "noise_seed"
    aggregate = aggregate_noise_rows(robust_rows, ["noise_level"])
    for r in aggregate:
        r.update(run_keys)
        r["aggregation"] = "mean"
    nonzero_noise = [r["accuracy_mean"] for r in aggregate if float(r["noise_level"]) > 0.0]
    row["gaussian_corruption_accuracy_mean"] = float(np.mean(nonzero_noise)) if nonzero_noise else float("nan")
    for r in aggregate:
        row[f"gaussian_corruption_accuracy_noise_{float(r['noise_level']):.2f}"] = r["accuracy_mean"]
    upsert_csv(main_path, [row], run_keys)
    upsert_csv(Path(output_dir) / "robustness_results.csv", robust_rows + aggregate, run_keys)

    boundary_dataset, boundary_margins = low_margin_subset(
        model,
        test_dataset,
        args.device,
        fraction=float(robustness.get("boundary_fraction", 0.10)),
        min_samples=int(robustness.get("boundary_min_samples", 100)),
        batch_size=batch_size,
    )
    boundary_loader = DataLoader(boundary_dataset, batch_size=batch_size, shuffle=False)
    boundary_rows = evaluate_gaussian_noise(model, boundary_loader, args.device, noise_levels, noise_seeds)
    for r in boundary_rows:
        r.update(run_keys)
        r["aggregation"] = "noise_seed"
        r["boundary_margin_mean"] = float(np.mean(boundary_margins))
    boundary_aggregate = aggregate_noise_rows(boundary_rows, ["noise_level"])
    for r in boundary_aggregate:
        r.update(run_keys)
        r["aggregation"] = "mean"
        r["boundary_margin_mean"] = float(np.mean(boundary_margins))
    upsert_csv(Path(output_dir) / "boundary_robustness_results.csv", boundary_rows + boundary_aggregate, run_keys)


def grid_runs(config):
    for dataset_name in config["datasets"]:
        for model_name in config["models"]:
            for method in config["methods"]:
                ratios = config.get("full_ratios", [1.0]) if method == "full" else config.get("reduction_ratios", [])
                for ratio in ratios:
                    for seed in config["seeds"]:
                        yield dataset_name, model_name, method, float(ratio), int(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Run the paper-level dataset geometry/model architecture grid.")
    parser.add_argument("--config", type=Path, default=EXPERIMENT_DIR / "configs" / "experiment_grid.yaml")
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--index_dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite_indices", action="store_true")
    parser.add_argument("--skip_diagnostics", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit on number of runs.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    args.device = torch.device(args.device)
    config = load_yaml(args.config)
    output_dir = ensure_dir(args.output_dir or resolve_config_path(config["output_dir"]))
    ensure_dir(Path(output_dir) / "models")
    ensure_dir(Path(output_dir) / "plots")

    if not args.skip_diagnostics:
        from compute_dataset_diagnostics import compute_diagnostics

        diag_path = Path(output_dir) / "dataset_diagnostics.csv"
        if not diag_path.exists() or args.overwrite:
            rows = []
            diag_config = config.get("diagnostics", {})
            for dataset_name in config["datasets"]:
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
            pd.DataFrame(rows).to_csv(diag_path, index=False)
            print(f"Saved dataset diagnostics to {diag_path}")

    runs = list(grid_runs(config))
    if args.limit is not None:
        runs = runs[: args.limit]
    completed = sum(
        run_complete(config, output_dir, normalize_dataset_name(dataset_name), model_name, method, ratio, seed)
        for dataset_name, model_name, method, ratio, seed in runs
    )
    print(f"Resume check: {completed}/{len(runs)} runs already complete; {len(runs) - completed} pending.")

    for dataset_name, model_name, method, ratio, seed in runs:
        run_one(config, dataset_name, model_name, method, ratio, seed, args)

    print("Grid run finished. Run scripts/analyze_results.py for rankings, plots, and summary.")


if __name__ == "__main__":
    main()
