import argparse
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENT_DIR / "results"
KEYS = ["dataset", "method", "reduction_ratio", "seed"]


def infer_dataset_from_filename(path):
    stem = path.stem
    prefix = "evaluation_"
    if not stem.startswith(prefix):
        return "unknown"

    remainder = stem[len(prefix):]
    known_datasets = ("cifar10", "mnist")
    for dataset in known_datasets:
        if remainder == dataset or remainder.startswith(f"{dataset}_"):
            return dataset
    return "unknown"


def parse_args():
    parser = argparse.ArgumentParser(description="Compare methods from evaluation CSV files.")
    parser.add_argument("--results_dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output_name", default="method_comparison.csv")
    parser.add_argument("--aggregate_name", default="method_comparison_aggregate.csv")
    return parser.parse_args()


def load_evaluations(results_dir):
    frames = []
    for path in sorted(results_dir.glob("evaluation_*.csv")):
        frame = pd.read_csv(path)
        if "dataset" not in frame.columns:
            frame.insert(0, "dataset", infer_dataset_from_filename(path))
        else:
            frame["dataset"] = frame["dataset"].fillna(infer_dataset_from_filename(path))
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=KEYS + ["accuracy", "mean_confidence", "ece"])
    return pd.concat(frames, ignore_index=True)


def add_baseline_deltas(df):
    rows = []
    group_cols = ["dataset", "seed"] if "dataset" in df.columns else ["seed"]
    for _, group in df.groupby(group_cols, dropna=False):
        baseline_rows = group[(group["method"] == "full") & (group["reduction_ratio"] == 1.0)]
        if baseline_rows.empty:
            rows.append(group)
            continue

        baseline = baseline_rows.iloc[0]
        group = group.copy()
        for metric in [
            "accuracy",
            "mean_confidence",
            "ece",
            "mean_corruption_error",
            "mean_ood_auroc",
            "mean_ood_fpr95",
        ]:
            if metric in group.columns:
                group[f"delta_{metric}_vs_full"] = group[metric] - baseline[metric]
        if "accuracy" in group.columns and baseline["accuracy"] != 0:
            group["accuracy_retained_vs_full"] = group["accuracy"] / baseline["accuracy"]
        rows.append(group)
    return pd.concat(rows, ignore_index=True) if rows else df


def add_rank(df):
    df = df.copy()
    rank_parts = []
    if "accuracy" in df:
        rank_parts.append(df["accuracy"].rank(ascending=False, method="min"))
    if "ece" in df:
        rank_parts.append(df["ece"].rank(ascending=True, method="min"))
    if "mean_corruption_error" in df:
        rank_parts.append(df["mean_corruption_error"].rank(ascending=True, method="min"))
    if "mean_ood_auroc" in df:
        rank_parts.append(df["mean_ood_auroc"].rank(ascending=False, method="min"))
    if "mean_ood_fpr95" in df:
        rank_parts.append(df["mean_ood_fpr95"].rank(ascending=True, method="min"))
    if rank_parts:
        df["overall_rank_score_lower_is_better"] = pd.concat(rank_parts, axis=1).mean(axis=1)
        df["overall_rank"] = df["overall_rank_score_lower_is_better"].rank(ascending=True, method="min")
    return df


def aggregate(df):
    numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col != "seed"]
    if not numeric_cols:
        return pd.DataFrame()
    group_cols = ["dataset", "method", "reduction_ratio"] if "dataset" in df.columns else ["method", "reduction_ratio"]
    agg = df.groupby(group_cols, as_index=False)[numeric_cols].agg(["mean", "std"])
    agg.columns = ["_".join([part for part in col if part]).rstrip("_") for col in agg.columns.to_flat_index()]
    sort_col = "overall_rank_score_lower_is_better_mean"
    if sort_col in agg.columns:
        return agg.sort_values([sort_col, "method"], na_position="last")
    return agg.sort_values(["method", "reduction_ratio"])


def main():
    args = parse_args()
    comparison = load_evaluations(args.results_dir)
    comparison = add_baseline_deltas(comparison)
    comparison = add_rank(comparison)
    sort_cols = [col for col in ["dataset", "seed", "method", "reduction_ratio"] if col in comparison.columns]
    comparison = comparison.sort_values(sort_cols).reset_index(drop=True)

    output_path = args.results_dir / args.output_name
    aggregate_path = args.results_dir / args.aggregate_name
    comparison.to_csv(output_path, index=False)
    aggregate(comparison).to_csv(aggregate_path, index=False)

    print(f"Saved detailed comparison to {output_path}")
    print(f"Saved aggregate comparison to {aggregate_path}")
    if not comparison.empty:
        preview_cols = [col for col in ["dataset", "method", "reduction_ratio", "seed", "accuracy", "ece", "overall_rank"] if col in comparison]
        print(comparison[preview_cols].sort_values("overall_rank").to_string(index=False))


if __name__ == "__main__":
    main()
