from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# Set to None to plot every method found in results.
# Example: {"random", "lsh", "coreset", "hybrid_2"}
PLOT_METHODS = {"full", "random", "lsh", "coreset", "hybrid_2", "grand"}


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


def load_evaluations():
    frames = []
    for path in sorted(RESULTS_DIR.glob("evaluation_*.csv")):
        frame = pd.read_csv(path)
        if "dataset" not in frame.columns:
            frame.insert(0, "dataset", infer_dataset_from_filename(path))
        else:
            frame["dataset"] = frame["dataset"].fillna(infer_dataset_from_filename(path))
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def plot_metric(df, metric, ylabel, filename):
    if df.empty or metric not in df:
        return
    plt.figure(figsize=(7, 4.5))
    group_cols = ["dataset", "method"] if "dataset" in df.columns else ["method"]
    for group_key, group in df.groupby(group_cols):
        label = " / ".join(str(part) for part in (group_key if isinstance(group_key, tuple) else (group_key,)))
        summary = (
            group.groupby("reduction_ratio")[metric]
            .agg(["mean", "std"])
            .reset_index()
            .sort_values("reduction_ratio")
        )
        plt.errorbar(
            summary["reduction_ratio"],
            summary["mean"],
            yerr=summary["std"].fillna(0),
            marker="o",
            capsize=3,
            label=label,
        )
    plt.xlabel("Reduction ratio")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=200)
    plt.close()


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    evaluation = load_evaluations()
    if evaluation.empty:
        print(f"No evaluation_*.csv files found in {RESULTS_DIR}")
        return
    if PLOT_METHODS is not None:
        evaluation = evaluation[evaluation["method"].isin(PLOT_METHODS)].copy()
        if evaluation.empty:
            print(f"No rows left after filtering methods with PLOT_METHODS={sorted(PLOT_METHODS)}")
            return

    evaluation.to_csv(RESULTS_DIR / "summary_evaluation.csv", index=False)
    plot_metric(evaluation, "accuracy", "Test accuracy", "accuracy_vs_reduction_ratio.png")
    plot_metric(evaluation, "ece", "Expected Calibration Error", "ece_vs_reduction_ratio.png")
    plot_metric(
        evaluation,
        "mean_corruption_error",
        "Mean Corruption Error",
        "mean_corruption_error_vs_reduction_ratio.png",
    )
    plot_metric(evaluation, "mean_ood_auroc", "Mean OoD AUROC", "mean_ood_auroc_vs_reduction_ratio.png")
    plot_metric(evaluation, "mean_ood_fpr95", "Mean OoD FPR@95", "mean_ood_fpr95_vs_reduction_ratio.png")
    plot_metric(evaluation, "mean_confidence", "Mean confidence", "confidence_vs_reduction_ratio.png")
    print(f"Saved plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
