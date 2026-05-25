import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = SCRIPT_DIR.parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

DATASET_ORDER = ["mnist", "colorizedmnist", "cifar10", "svhn"]
MODEL_ORDER = ["simplecnn", "deepercnn", "resnet18"]


def load_yaml(path):
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required for scripts/analyze_results.py. Install pyyaml.") from exc
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_line_plot(df, x, y, hue, path, title):
    import matplotlib.pyplot as plt

    if df.empty:
        return
    plt.figure(figsize=(9, 5))
    for name, group in df.groupby(hue):
        group = group.sort_values(x)
        plt.plot(group[x], group[y], marker="o", label=str(name))
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=250)
    plt.close()


def save_heatmap(matrix, path, title):
    import matplotlib.pyplot as plt

    if matrix.empty:
        return
    fig, ax = plt.subplots(figsize=(max(7, matrix.shape[1] * 1.2), max(4, matrix.shape[0] * 0.7)))
    text_values = matrix.astype(str).values
    code_map = {value: idx for idx, value in enumerate(sorted(pd.unique(matrix.values.ravel())))}
    numeric = matrix.map(lambda value: code_map[value]).values
    ax.imshow(numeric, aspect="auto", cmap="tab20")
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_yticklabels(matrix.index)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, text_values[i, j], ha="center", va="center", fontsize=8)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=250)
    plt.close()


def save_corr_heatmap(corr, path, title):
    import matplotlib.pyplot as plt

    if corr.empty:
        return
    fig, ax = plt.subplots(figsize=(max(7, corr.shape[1] * 0.9), max(5, corr.shape[0] * 0.5)))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(corr.shape[1]))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(corr.shape[0]))
    ax.set_yticklabels(corr.index)
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=250)
    plt.close()


def format_ratio(value):
    return f"{float(value):.2f}".replace(".", "p")


def ordered_values(values, preferred_order):
    present = list(pd.unique(values))
    ordered = [value for value in preferred_order if value in present]
    ordered.extend(sorted(value for value in present if value not in ordered))
    return ordered


def sort_dataset_model_ratio(frame):
    sorted_frame = frame.copy()
    sorted_frame["_dataset_order"] = sorted_frame["dataset"].apply(
        lambda value: DATASET_ORDER.index(value) if value in DATASET_ORDER else len(DATASET_ORDER)
    )
    sorted_frame["_model_order"] = sorted_frame["model"].apply(
        lambda value: MODEL_ORDER.index(value) if value in MODEL_ORDER else len(MODEL_ORDER)
    )
    return sorted_frame.sort_values(["_dataset_order", "_model_order", "reduction_ratio"]).drop(
        columns=["_dataset_order", "_model_order"]
    )


def sort_dataset_model(frame, extra_cols=None):
    sorted_frame = frame.copy()
    sorted_frame["_dataset_order"] = sorted_frame["dataset"].apply(
        lambda value: DATASET_ORDER.index(value) if value in DATASET_ORDER else len(DATASET_ORDER)
    )
    sorted_frame["_model_order"] = sorted_frame["model"].apply(
        lambda value: MODEL_ORDER.index(value) if value in MODEL_ORDER else len(MODEL_ORDER)
    )
    sort_cols = ["_dataset_order", "_model_order"]
    if extra_cols:
        sort_cols.extend(extra_cols)
    return sorted_frame.sort_values(sort_cols).drop(columns=["_dataset_order", "_model_order"])


def save_metric_table_png(summary, metric, path, title, higher_is_better=True, value_format="{:.4f}"):
    import matplotlib.pyplot as plt

    if summary.empty or metric not in summary:
        return

    table_data = summary.copy()
    table_data["model_ratio"] = table_data.apply(
        lambda row: f"{row['model']} / {row['reduction_ratio']:.2f}",
        axis=1,
    )
    matrix = table_data.pivot_table(
        index="model_ratio",
        columns="method",
        values=metric,
        aggfunc="mean",
    )
    if matrix.empty:
        return

    row_order = [
        f"{row.model} / {row.reduction_ratio:.2f}"
        for row in sort_dataset_model_ratio(table_data[["dataset", "model", "reduction_ratio"]].drop_duplicates()).itertuples()
    ]
    matrix = matrix.reindex([row for row in row_order if row in matrix.index])
    methods = sorted(matrix.columns)
    matrix = matrix[methods]
    row_target = matrix.max(axis=1) if higher_is_better else matrix.min(axis=1)
    col_target = matrix.max(axis=0) if higher_is_better else matrix.min(axis=0)
    row_best = matrix.eq(row_target, axis=0)
    col_best = matrix.eq(col_target, axis=1)

    display = matrix.map(lambda value: "" if pd.isna(value) else value_format.format(value))
    fig, ax = plt.subplots(figsize=(max(8, len(methods) * 1.2), max(4, len(matrix) * 0.36 + 1.4)))
    ax.axis("off")
    table = ax.table(
        cellText=display.values,
        rowLabels=display.index,
        colLabels=display.columns,
        loc="center",
        cellLoc="center",
        rowLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.25)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if row == 0:
            cell.set_facecolor("#24292f")
            cell.set_text_props(color="white", weight="bold")
        elif col == -1:
            cell.set_facecolor("#f6f8fa")
            cell.set_text_props(weight="bold")
        else:
            is_row_best = bool(row_best.iloc[row - 1, col])
            is_col_best = bool(col_best.iloc[row - 1, col])
            if is_row_best and is_col_best:
                cell.set_facecolor("#7c3aed")
                cell.set_text_props(color="white", weight="bold")
            elif is_row_best:
                cell.set_facecolor("#2da44e")
                cell.set_text_props(color="white", weight="bold")
            elif is_col_best:
                cell.set_facecolor("#bfdbfe")

    ax.set_title(title, fontsize=12, pad=16)
    best_word = "max" if higher_is_better else "min"
    legend = f"green = row {best_word}, blue = column {best_word}, purple = both"
    fig.text(0.5, 0.02, legend, ha="center", fontsize=8, color="#57606a")
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(path, dpi=250)
    plt.close()


def save_best_method_by_metric_table(metric_frames, path, title):
    import matplotlib.pyplot as plt

    frames = [frame for frame in metric_frames if not frame["data"].empty]
    if not frames:
        return

    row_frame = pd.DataFrame(
        {
            "dataset": row.dataset,
            "model": row.model,
            "reduction_ratio": row.reduction_ratio,
        }
        for frame in frames
        for row in frame["data"][["dataset", "model", "reduction_ratio"]].drop_duplicates().itertuples()
    )
    row_frame = sort_dataset_model_ratio(row_frame.drop_duplicates())
    row_keys = list(row_frame[["dataset", "model", "reduction_ratio"]].itertuples(index=False, name=None))
    if not row_keys:
        return

    row_labels = [f"{model} / {ratio:.2f}" for _, model, ratio in row_keys]
    col_labels = [frame["label"] for frame in frames]
    table_values = []

    for dataset, model, ratio in row_keys:
        row_values = []
        for frame in frames:
            metric = frame["metric"]
            data = frame["data"]
            subset = data[
                (data["dataset"] == dataset)
                & (data["model"] == model)
                & (data["reduction_ratio"] == ratio)
                & data[metric].notna()
            ]
            if subset.empty:
                row_values.append("")
                continue
            target_idx = subset[metric].idxmax() if frame["higher_is_better"] else subset[metric].idxmin()
            winner = subset.loc[target_idx]
            row_values.append(f"{winner['method']}\n({frame['value_format'].format(winner[metric])})")
        table_values.append(row_values)

    fig, ax = plt.subplots(figsize=(max(9, len(col_labels) * 1.45), max(4, len(row_labels) * 0.48 + 1.4)))
    ax.axis("off")
    table = ax.table(
        cellText=table_values,
        rowLabels=row_labels,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        rowLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.7)

    method_colors = {
        "random": "#fff8c5",
        "coreset": "#dbeafe",
        "lsh": "#dcfce7",
        "hybrid_2": "#f3e8ff",
        "grand": "#ffedd5",
        "distillation": "#e0f2fe",
        "hybrid_coreset_lsh": "#fce7f3",
        "coreset_kmean": "#e5e7eb",
    }
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if row == 0:
            cell.set_facecolor("#24292f")
            cell.set_text_props(color="white", weight="bold")
        elif col == -1:
            cell.set_facecolor("#f6f8fa")
            cell.set_text_props(weight="bold")
        else:
            method = table_values[row - 1][col].split("\n", 1)[0]
            cell.set_facecolor(method_colors.get(method, "white"))
            cell.set_text_props(weight="bold")

    ax.set_title(title, fontsize=12, pad=16)
    fig.text(0.5, 0.02, "Each cell shows best reduced method for that metric; value in parentheses.", ha="center", fontsize=8, color="#57606a")
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(path, dpi=250)
    plt.close()


def build_composite_rankings(summary, robust, boundary, excluded_methods=None):
    excluded_methods = set(excluded_methods or ["full"])
    reduced = summary[~summary["method"].isin(excluded_methods)].copy()
    robust_summary = summarize_robustness_table(robust, "robustness_accuracy_mean")
    boundary_summary = summarize_robustness_table(boundary, "boundary_robustness_accuracy_mean")

    merge_cols = ["dataset", "model", "method", "reduction_ratio"]
    for extra in (robust_summary, boundary_summary):
        if not extra.empty:
            reduced = reduced.merge(extra[merge_cols + [col for col in extra.columns if col not in merge_cols]], on=merge_cols, how="left")

    metric_specs = [
        ("accuracy_mean", False),
        ("ece_mean", True),
        ("mean_confidence", False),
        ("training_time_sec", True),
        ("robustness_accuracy_mean", False),
        ("boundary_robustness_accuracy_mean", False),
    ]
    rank_cols = []
    group_cols = ["dataset", "model", "reduction_ratio"]
    for metric, ascending in metric_specs:
        if metric not in reduced:
            continue
        rank_col = f"{metric}_rank"
        reduced[rank_col] = reduced.groupby(group_cols)[metric].rank(ascending=ascending, method="average")
        rank_cols.append(rank_col)

    reduced["composite_rank"] = reduced[rank_cols].mean(axis=1, skipna=True)
    method_scores = (
        reduced.groupby(["dataset", "model", "method"], as_index=False)
        .agg(
            composite_rank_mean=("composite_rank", "mean"),
            composite_rank_std=("composite_rank", "std"),
            n_ratios=("reduction_ratio", "nunique"),
        )
        .sort_values(["dataset", "model", "composite_rank_mean", "composite_rank_std", "method"])
    )
    method_scores["overall_rank"] = method_scores.groupby(["dataset", "model"])["composite_rank_mean"].rank(
        ascending=True,
        method="min",
    )
    winners = method_scores.loc[method_scores.groupby(["dataset", "model"])["composite_rank_mean"].idxmin()].copy()
    reduced = sort_dataset_model(reduced, ["reduction_ratio", "method"])
    method_scores = sort_dataset_model(method_scores, ["overall_rank", "method"])
    winners = sort_dataset_model(winners)
    return reduced, method_scores, winners


def save_composite_best_table(winners, path, title):
    import matplotlib.pyplot as plt

    if winners.empty:
        return
    matrix = winners.pivot(index="dataset", columns="model", values="method").fillna("missing")
    dataset_order = [dataset for dataset in DATASET_ORDER if dataset in matrix.index]
    dataset_order.extend(sorted(dataset for dataset in matrix.index if dataset not in dataset_order))
    model_order = [model for model in MODEL_ORDER if model in matrix.columns]
    model_order.extend(sorted(model for model in matrix.columns if model not in model_order))
    matrix = matrix.reindex(index=dataset_order, columns=model_order)
    score_matrix = winners.pivot(index="dataset", columns="model", values="composite_rank_mean").reindex(
        index=dataset_order,
        columns=model_order,
    )
    text_values = matrix.copy()
    for dataset in matrix.index:
        for model in matrix.columns:
            score = score_matrix.loc[dataset, model]
            if pd.notna(score):
                text_values.loc[dataset, model] = f"{matrix.loc[dataset, model]}\n(rank {score:.2f})"

    fig, ax = plt.subplots(figsize=(max(7, matrix.shape[1] * 1.5), max(4, matrix.shape[0] * 0.75)))
    method_codes = {value: idx for idx, value in enumerate(sorted(pd.unique(matrix.values.ravel())))}
    numeric = matrix.map(lambda value: method_codes[value]).values
    ax.imshow(numeric, aspect="auto", cmap="tab20")
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_yticklabels(matrix.index)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, text_values.iloc[i, j], ha="center", va="center", fontsize=8)
    ax.set_title(title)
    fig.text(
        0.5,
        0.02,
        "Lower composite rank is better; ranks are averaged across accuracy, ECE, confidence, train time, robustness, and boundary robustness.",
        ha="center",
        fontsize=8,
        color="#57606a",
    )
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(path, dpi=250)
    plt.close()


def save_composite_behavior_plots(method_scores, plots_dir, suffix):
    import matplotlib.pyplot as plt

    if method_scores.empty:
        return

    methods = sorted(method_scores["method"].unique())
    method_colors = {
        "random": "#d97706",
        "coreset": "#2563eb",
        "lsh": "#16a34a",
        "hybrid_2": "#7c3aed",
        "grand": "#ea580c",
        "distillation": "#0284c7",
        "hybrid_coreset_lsh": "#db2777",
        "coreset_kmean": "#4b5563",
    }
    models = ordered_values(method_scores["model"], MODEL_ORDER)
    datasets = ordered_values(method_scores["dataset"], DATASET_ORDER)

    fig, axes = plt.subplots(1, len(models), figsize=(max(11, len(models) * 4), 4.2), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        model_df = method_scores[method_scores["model"] == model]
        for method in methods:
            method_df = model_df[model_df["method"] == method].set_index("dataset").reindex(datasets).reset_index()
            if method_df["composite_rank_mean"].notna().any():
                ax.plot(
                    method_df["dataset"],
                    method_df["composite_rank_mean"],
                    marker="o",
                    label=method,
                    color=method_colors.get(method),
                )
        ax.set_title(model)
        ax.set_xlabel("Dataset")
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", rotation=35)
    axes[0].set_ylabel("Composite rank mean (lower is better)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(methods), 5), frameon=False)
    fig.suptitle("Method behavior across datasets with fixed model", y=0.98)
    plt.tight_layout(rect=(0, 0.14, 1, 0.93))
    plt.savefig(plots_dir / f"composite_rank_methods_across_datasets_by_model_{suffix}.png", dpi=250)
    plt.close()

    fig, axes = plt.subplots(1, len(datasets), figsize=(max(13, len(datasets) * 3.6), 4.2), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    for ax, dataset in zip(axes, datasets):
        dataset_df = method_scores[method_scores["dataset"] == dataset]
        for method in methods:
            method_df = dataset_df[dataset_df["method"] == method].set_index("model").reindex(models).reset_index()
            if method_df["composite_rank_mean"].notna().any():
                ax.plot(
                    method_df["model"],
                    method_df["composite_rank_mean"],
                    marker="o",
                    label=method,
                    color=method_colors.get(method),
                )
        ax.set_title(dataset)
        ax.set_xlabel("Model")
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", rotation=35)
    axes[0].set_ylabel("Composite rank mean (lower is better)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(methods), 5), frameon=False)
    fig.suptitle("Method behavior across models with fixed dataset", y=0.98)
    plt.tight_layout(rect=(0, 0.14, 1, 0.93))
    plt.savefig(plots_dir / f"composite_rank_methods_across_models_by_dataset_{suffix}.png", dpi=250)
    plt.close()


def save_metric_behavior_line_plots(summary, metric, plots_dir, suffix, ylabel, title_prefix, higher_is_better=True):
    import matplotlib.pyplot as plt

    if summary.empty or metric not in summary:
        return

    plot_data = (
        summary.groupby(["dataset", "model", "method"], as_index=False)[metric]
        .mean()
        .dropna(subset=[metric])
    )
    if plot_data.empty:
        return

    methods = sorted(plot_data["method"].unique())
    method_colors = {
        "random": "#d97706",
        "coreset": "#2563eb",
        "lsh": "#16a34a",
        "hybrid_2": "#7c3aed",
        "grand": "#ea580c",
        "distillation": "#0284c7",
        "hybrid_coreset_lsh": "#db2777",
        "coreset_kmean": "#4b5563",
    }
    models = ordered_values(plot_data["model"], MODEL_ORDER)
    datasets = ordered_values(plot_data["dataset"], DATASET_ORDER)

    fig, axes = plt.subplots(1, len(models), figsize=(max(11, len(models) * 4), 4.2), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        model_df = plot_data[plot_data["model"] == model]
        for method in methods:
            method_df = model_df[model_df["method"] == method].set_index("dataset").reindex(datasets).reset_index()
            if method_df[metric].notna().any():
                ax.plot(
                    method_df["dataset"],
                    method_df[metric],
                    marker="o",
                    linewidth=2,
                    label=method,
                    color=method_colors.get(method),
                )
        ax.set_title(model)
        ax.set_xlabel("Dataset")
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", rotation=35)
    axes[0].set_ylabel(ylabel)
    if not higher_is_better:
        axes[0].invert_yaxis()
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(methods), 5), frameon=False)
    fig.suptitle(f"{title_prefix} across datasets with fixed model", y=0.98)
    plt.tight_layout(rect=(0, 0.14, 1, 0.93))
    plt.savefig(plots_dir / f"{suffix}_methods_across_datasets_by_model.png", dpi=250)
    plt.close()

    fig, axes = plt.subplots(1, len(datasets), figsize=(max(13, len(datasets) * 3.6), 4.2), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    for ax, dataset in zip(axes, datasets):
        dataset_df = plot_data[plot_data["dataset"] == dataset]
        for method in methods:
            method_df = dataset_df[dataset_df["method"] == method].set_index("model").reindex(models).reset_index()
            if method_df[metric].notna().any():
                ax.plot(
                    method_df["model"],
                    method_df[metric],
                    marker="o",
                    linewidth=2,
                    label=method,
                    color=method_colors.get(method),
                )
        ax.set_title(dataset)
        ax.set_xlabel("Model")
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", rotation=35)
    axes[0].set_ylabel(ylabel)
    if not higher_is_better:
        axes[0].invert_yaxis()
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(methods), 5), frameon=False)
    fig.suptitle(f"{title_prefix} across models with fixed dataset", y=0.98)
    plt.tight_layout(rect=(0, 0.14, 1, 0.93))
    plt.savefig(plots_dir / f"{suffix}_methods_across_models_by_dataset.png", dpi=250)
    plt.close()


def save_metric_panel_plots(metric_rows, plots_dir, suffix):
    import matplotlib.pyplot as plt

    if metric_rows.empty:
        return

    metrics = [
        ("accuracy_mean", "Accuracy", True),
        ("ece_mean", "ECE", False),
        ("mean_confidence", "Confidence", True),
        ("training_time_sec", "Train time", False),
        ("robustness_accuracy_mean", "Robustness", True),
        ("boundary_robustness_accuracy_mean", "Boundary rob.", True),
    ]
    metrics = [(metric, label, higher) for metric, label, higher in metrics if metric in metric_rows.columns]
    if not metrics:
        return

    plot_data = metric_rows.groupby(["dataset", "model", "method"], as_index=False)[
        [metric for metric, _, _ in metrics]
    ].mean()
    methods = sorted(plot_data["method"].unique())
    datasets = ordered_values(plot_data["dataset"], DATASET_ORDER)
    models = ordered_values(plot_data["model"], MODEL_ORDER)
    method_colors = {
        "random": "#d97706",
        "coreset": "#2563eb",
        "lsh": "#16a34a",
        "hybrid_2": "#7c3aed",
        "grand": "#ea580c",
        "distillation": "#0284c7",
        "hybrid_coreset_lsh": "#db2777",
        "coreset_kmean": "#4b5563",
    }

    for model in models:
        model_df = plot_data[plot_data["model"] == model]
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
        axes = axes.ravel()
        for ax, (metric, label, higher_is_better) in zip(axes, metrics):
            for method in methods:
                method_df = model_df[model_df["method"] == method].set_index("dataset").reindex(datasets).reset_index()
                if method_df[metric].notna().any():
                    ax.plot(
                        method_df["dataset"],
                        method_df[metric],
                        marker="o",
                        linewidth=2,
                        label=method,
                        color=method_colors.get(method),
                    )
            direction = "higher better" if higher_is_better else "lower better"
            ax.set_title(f"{label} ({direction})")
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis="x", rotation=35)
        for ax in axes[len(metrics):]:
            ax.axis("off")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(len(methods), 5), frameon=False)
        fig.suptitle(f"Metric behavior across datasets - {model}", y=0.98)
        plt.tight_layout(rect=(0, 0.08, 1, 0.94))
        plt.savefig(plots_dir / f"metric_panel_across_datasets_model_{model}_{suffix}.png", dpi=250)
        plt.close()

    for dataset in datasets:
        dataset_df = plot_data[plot_data["dataset"] == dataset]
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
        axes = axes.ravel()
        for ax, (metric, label, higher_is_better) in zip(axes, metrics):
            for method in methods:
                method_df = dataset_df[dataset_df["method"] == method].set_index("model").reindex(models).reset_index()
                if method_df[metric].notna().any():
                    ax.plot(
                        method_df["model"],
                        method_df[metric],
                        marker="o",
                        linewidth=2,
                        label=method,
                        color=method_colors.get(method),
                    )
            direction = "higher better" if higher_is_better else "lower better"
            ax.set_title(f"{label} ({direction})")
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis="x", rotation=35)
        for ax in axes[len(metrics):]:
            ax.axis("off")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(len(methods), 5), frameon=False)
        fig.suptitle(f"Metric behavior across models - {dataset}", y=0.98)
        plt.tight_layout(rect=(0, 0.08, 1, 0.94))
        plt.savefig(plots_dir / f"metric_panel_across_models_dataset_{dataset}_{suffix}.png", dpi=250)
        plt.close()


def summarize_rankings(main):
    grouped = (
        main.groupby(["dataset", "model", "method", "reduction_ratio"], dropna=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            ece_mean=("ece", "mean"),
            mean_confidence=("mean_confidence", "mean"),
            training_time_sec=("training_time_sec", "mean"),
            n_runs=("seed", "nunique"),
        )
        .reset_index()
    )
    grouped["accuracy_rank"] = grouped.groupby(["dataset", "model", "reduction_ratio"])["accuracy_mean"].rank(
        ascending=False,
        method="min",
    )
    grouped["ece_rank"] = grouped.groupby(["dataset", "model", "reduction_ratio"])["ece_mean"].rank(
        ascending=True,
        method="min",
    )
    return grouped


def summarize_robustness_table(frame, metric_name):
    if frame.empty:
        return pd.DataFrame()
    mean_rows = frame[frame["aggregation"] == "mean"].copy()
    if mean_rows.empty:
        return pd.DataFrame()
    return (
        mean_rows.groupby(["dataset", "model", "method", "reduction_ratio"], dropna=False)
        .agg(**{metric_name: ("accuracy_mean", "mean")})
        .reset_index()
    )


def automatic_summary(main, diagnostics):
    lines = []
    best = (
        main.groupby(["dataset", "model", "method"], dropna=False)["accuracy"]
        .mean()
        .reset_index()
        .sort_values("accuracy", ascending=False)
    )
    winners = best.loc[best.groupby(["dataset", "model"])["accuracy"].idxmax()]
    dataset_winners = winners.groupby("dataset")["method"].agg(lambda s: ", ".join(sorted(set(s))))
    arch_changes = winners.groupby("dataset")["method"].nunique()

    lines.append("Automatic scientific summary")
    lines.append(f"- Best method changes across datasets: {'yes' if dataset_winners.nunique() > 1 else 'no'}.")
    lines.append(f"- Best method changes across architectures: {'yes' if (arch_changes > 1).any() else 'no'}.")

    if not diagnostics.empty:
        perf = main.groupby(["dataset", "method"])["accuracy"].mean().reset_index()
        pivot = perf.pivot(index="dataset", columns="method", values="accuracy")
        gaps = pivot.subtract(pivot.get("random"), axis=0) if "random" in pivot else pivot
        joined = diagnostics.set_index("dataset").join(gaps, how="inner", rsuffix="_gap")
        numeric = joined.select_dtypes(include=[np.number])
        corr = numeric.corr()
        method_cols = [col for col in gaps.columns if col in corr.columns]
        diag_cols = [col for col in diagnostics.columns if col in corr.index]
        assoc = []
        for method in method_cols:
            vals = corr.loc[diag_cols, method].dropna().sort_values(key=lambda s: s.abs(), ascending=False)
            if not vals.empty:
                assoc.append(f"{method}: {vals.index[0]} ({vals.iloc[0]:+.2f})")
        lines.append("- Strongest diagnostic/performance-gap associations: " + ("; ".join(assoc) if assoc else "not enough data."))
    else:
        lines.append("- Diagnostic associations: unavailable because dataset_diagnostics.csv is missing.")

    if "hybrid_2" in main["method"].unique():
        hybrid_wins = (winners["method"] == "hybrid_2").sum()
        total = len(winners)
        if hybrid_wins == total and total:
            hybrid_text = "hybrid_2 is consistently best in the completed grid."
        elif hybrid_wins:
            hybrid_text = f"hybrid_2 is best in {hybrid_wins}/{total} dataset-model pairs, so it appears condition-dependent."
        else:
            hybrid_text = "hybrid_2 is not the best method in the completed grid."
        lines.append(f"- Hybrid_2 conclusion: {hybrid_text}")
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze paper-grid dataset reduction results.")
    parser.add_argument("--config", type=Path, default=EXPERIMENT_DIR / "configs" / "experiment_grid.yaml")
    parser.add_argument("--output_dir", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_yaml(args.config)
    output_dir = Path(args.output_dir or config.get("output_dir", EXPERIMENT_DIR / "paper_results"))
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    main_path = output_dir / "main_results.csv"
    if not main_path.exists():
        raise FileNotFoundError(f"Missing {main_path}. Run scripts/run_grid.py first.")
    main = pd.read_csv(main_path)
    diagnostics_path = output_dir / "dataset_diagnostics.csv"
    diagnostics = pd.read_csv(diagnostics_path) if diagnostics_path.exists() else pd.DataFrame()

    summary = sort_dataset_model(summarize_rankings(main), ["reduction_ratio", "method"])
    summary.to_csv(output_dir / "summary_by_dataset_model_method.csv", index=False)

    mean_main = main.groupby(["dataset", "model", "method", "reduction_ratio"], as_index=False).agg(
        accuracy=("accuracy", "mean"),
        ece=("ece", "mean"),
    )
    for dataset_name, dataset_df in mean_main.groupby("dataset"):
        save_line_plot(
            dataset_df,
            "reduction_ratio",
            "accuracy",
            "method",
            plots_dir / f"accuracy_vs_ratio_by_method_{dataset_name}.png",
            f"Accuracy vs ratio by method ({dataset_name})",
        )
        save_line_plot(
            dataset_df,
            "reduction_ratio",
            "ece",
            "method",
            plots_dir / f"ece_vs_ratio_by_method_{dataset_name}.png",
            f"ECE vs ratio by method ({dataset_name})",
        )

    robust = pd.DataFrame()
    robust_path = output_dir / "robustness_results.csv"
    if robust_path.exists():
        robust = pd.read_csv(robust_path)
        robust = robust[robust["aggregation"] == "mean"]
        robust_mean = robust.groupby(["method", "noise_level"], as_index=False)["accuracy_mean"].mean()
        save_line_plot(
            robust_mean,
            "noise_level",
            "accuracy_mean",
            "method",
            plots_dir / "robustness_curves_under_gaussian_noise.png",
            "Gaussian noise robustness",
        )

    boundary = pd.DataFrame()
    boundary_path = output_dir / "boundary_robustness_results.csv"
    if boundary_path.exists():
        boundary = pd.read_csv(boundary_path)
        boundary = boundary[boundary["aggregation"] == "mean"]
        boundary_mean = boundary.groupby(["method", "noise_level"], as_index=False)["accuracy_mean"].mean()
        save_line_plot(
            boundary_mean,
            "noise_level",
            "accuracy_mean",
            "method",
            plots_dir / "boundary_robustness_curves.png",
            "Boundary subset robustness",
        )

    winners = summary.loc[summary.groupby(["dataset", "model"])["accuracy_mean"].idxmax()]
    best_matrix = winners.pivot(index="dataset", columns="model", values="method").fillna("missing")
    best_matrix = best_matrix.reindex(
        index=[dataset for dataset in DATASET_ORDER if dataset in best_matrix.index],
        columns=[model for model in MODEL_ORDER if model in best_matrix.columns],
    )
    save_heatmap(best_matrix, plots_dir / "best_method_per_dataset_model.png", "Best method per dataset/model")

    reduced_summary = summary[summary["method"] != "full"]
    if not reduced_summary.empty:
        reduced_winners = reduced_summary.loc[
            reduced_summary.groupby(["dataset", "model"])["accuracy_mean"].idxmax()
        ]
        reduced_best_matrix = reduced_winners.pivot(index="dataset", columns="model", values="method").fillna(
            "missing"
        )
        reduced_best_matrix = reduced_best_matrix.reindex(
            index=[dataset for dataset in DATASET_ORDER if dataset in reduced_best_matrix.index],
            columns=[model for model in MODEL_ORDER if model in reduced_best_matrix.columns],
        )
        save_heatmap(
            reduced_best_matrix,
            plots_dir / "best_method_per_dataset_model_no_full.png",
            "Best reduced method per dataset/model",
        )

        for ratio, ratio_summary in reduced_summary.groupby("reduction_ratio"):
            ratio_winners = ratio_summary.loc[
                ratio_summary.groupby(["dataset", "model"])["accuracy_mean"].idxmax()
            ]
            ratio_matrix = ratio_winners.pivot(index="dataset", columns="model", values="method").fillna("missing")
            ratio_matrix = ratio_matrix.reindex(
                index=[dataset for dataset in DATASET_ORDER if dataset in ratio_matrix.index],
                columns=[model for model in MODEL_ORDER if model in ratio_matrix.columns],
            )
            save_heatmap(
                ratio_matrix,
                plots_dir / f"best_method_per_dataset_model_ratio{format_ratio(ratio)}_no_full.png",
                f"Best reduced method per dataset/model (ratio {ratio:.2f})",
            )

        tables_dir = output_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        table_specs = [
            ("accuracy_mean", "accuracy", "Accuracy", True, "{:.4f}"),
            ("ece_mean", "ece", "ECE", False, "{:.4f}"),
            ("mean_confidence", "confidence", "Mean confidence", True, "{:.4f}"),
            ("training_time_sec", "training_time", "Training time (sec)", False, "{:.1f}"),
        ]
        for dataset_name in ordered_values(reduced_summary["dataset"], DATASET_ORDER):
            dataset_summary = reduced_summary[reduced_summary["dataset"] == dataset_name]
            for metric, slug, label, higher_is_better, value_format in table_specs:
                save_metric_table_png(
                    dataset_summary,
                    metric,
                    tables_dir / f"summary_{slug}_table_{dataset_name}_no_full.png",
                    f"{label} summary without full ({dataset_name})",
                    higher_is_better=higher_is_better,
                    value_format=value_format,
                )

        robustness_tables = [
            (
                summarize_robustness_table(robust, "robustness_accuracy_mean"),
                "robustness",
                "Gaussian robustness mean accuracy",
            ),
            (
                summarize_robustness_table(boundary, "boundary_robustness_accuracy_mean"),
                "boundary_robustness",
                "Boundary robustness mean accuracy",
            ),
        ]
        for robustness_summary, slug, label in robustness_tables:
            if robustness_summary.empty:
                continue
            robustness_summary = robustness_summary[robustness_summary["method"] != "full"]
            for dataset_name in ordered_values(robustness_summary["dataset"], DATASET_ORDER):
                dataset_summary = robustness_summary[robustness_summary["dataset"] == dataset_name]
                save_metric_table_png(
                    dataset_summary,
                    f"{slug}_accuracy_mean",
                    tables_dir / f"summary_{slug}_table_{dataset_name}_no_full.png",
                    f"{label} without full ({dataset_name})",
                    higher_is_better=True,
                    value_format="{:.4f}",
                )

        robustness_summary = summarize_robustness_table(robust, "robustness_accuracy_mean")
        boundary_summary = summarize_robustness_table(boundary, "boundary_robustness_accuracy_mean")
        metric_sources = [
            {
                "data": reduced_summary,
                "metric": "accuracy_mean",
                "label": "Accuracy",
                "higher_is_better": True,
                "value_format": "{:.4f}",
            },
            {
                "data": reduced_summary,
                "metric": "ece_mean",
                "label": "ECE",
                "higher_is_better": False,
                "value_format": "{:.4f}",
            },
            {
                "data": reduced_summary,
                "metric": "mean_confidence",
                "label": "Confidence",
                "higher_is_better": True,
                "value_format": "{:.4f}",
            },
            {
                "data": reduced_summary,
                "metric": "training_time_sec",
                "label": "Train time",
                "higher_is_better": False,
                "value_format": "{:.1f}",
            },
            {
                "data": robustness_summary[robustness_summary["method"] != "full"]
                if not robustness_summary.empty
                else robustness_summary,
                "metric": "robustness_accuracy_mean",
                "label": "Robustness",
                "higher_is_better": True,
                "value_format": "{:.4f}",
            },
            {
                "data": boundary_summary[boundary_summary["method"] != "full"]
                if not boundary_summary.empty
                else boundary_summary,
                "metric": "boundary_robustness_accuracy_mean",
                "label": "Boundary rob.",
                "higher_is_better": True,
                "value_format": "{:.4f}",
            },
        ]
        for dataset_name in ordered_values(reduced_summary["dataset"], DATASET_ORDER):
            dataset_metric_sources = []
            for source in metric_sources:
                data = source["data"]
                source_copy = source.copy()
                source_copy["data"] = data[data["dataset"] == dataset_name].copy() if not data.empty else data
                dataset_metric_sources.append(source_copy)
            save_best_method_by_metric_table(
                dataset_metric_sources,
                tables_dir / f"best_method_by_metric_table_{dataset_name}_no_full.png",
                f"Best reduced method by metric ({dataset_name})",
            )

        composite_rows, composite_scores, composite_winners = build_composite_rankings(summary, robust, boundary)
        composite_rows.to_csv(output_dir / "composite_metric_ranks_by_row_no_full.csv", index=False)
        composite_scores.to_csv(output_dir / "composite_method_scores_no_full.csv", index=False)
        composite_winners.to_csv(output_dir / "composite_best_method_by_dataset_model_no_full.csv", index=False)
        save_composite_best_table(
            composite_winners,
            tables_dir / "composite_best_method_by_dataset_model_no_full.png",
            "Best reduced method by composite metric rank",
        )
        save_composite_behavior_plots(composite_scores, plots_dir, "no_full")
        save_metric_behavior_line_plots(
            reduced_summary,
            "accuracy_mean",
            plots_dir,
            "accuracy_mean_no_full",
            "Accuracy mean",
            "Accuracy",
            higher_is_better=True,
        )
        save_metric_panel_plots(composite_rows, plots_dir, "no_full")

        no_hybrid_rows, no_hybrid_scores, no_hybrid_winners = build_composite_rankings(
            summary,
            robust,
            boundary,
            excluded_methods={"full", "hybrid_2"},
        )
        no_hybrid_rows.to_csv(
            output_dir / "composite_metric_ranks_by_row_no_full_no_hybrid_2.csv",
            index=False,
        )
        no_hybrid_scores.to_csv(output_dir / "composite_method_scores_no_full_no_hybrid_2.csv", index=False)
        no_hybrid_winners.to_csv(
            output_dir / "composite_best_method_by_dataset_model_no_full_no_hybrid_2.csv",
            index=False,
        )
        save_composite_best_table(
            no_hybrid_winners,
            tables_dir / "composite_best_method_by_dataset_model_no_full_no_hybrid_2.png",
            "Best reduced method by composite metric rank without hybrid_2",
        )
        save_composite_behavior_plots(no_hybrid_scores, plots_dir, "no_full_no_hybrid_2")
        save_metric_behavior_line_plots(
            summary[~summary["method"].isin({"full", "hybrid_2"})],
            "accuracy_mean",
            plots_dir,
            "accuracy_mean_no_full_no_hybrid_2",
            "Accuracy mean",
            "Accuracy without hybrid_2",
            higher_is_better=True,
        )
        save_metric_panel_plots(no_hybrid_rows, plots_dir, "no_full_no_hybrid_2")

    if not diagnostics.empty:
        perf = main.groupby(["dataset", "method"])["accuracy"].mean().reset_index()
        pivot = perf.pivot(index="dataset", columns="method", values="accuracy")
        gaps = pivot.subtract(pivot.get("random"), axis=0) if "random" in pivot else pivot
        joined = diagnostics.set_index("dataset").join(gaps, how="inner", rsuffix="_gap")
        corr = joined.select_dtypes(include=[np.number]).corr()
        method_cols = [col for col in gaps.columns if col in corr.columns]
        diag_cols = [col for col in diagnostics.columns if col in corr.index]
        save_corr_heatmap(
            corr.loc[diag_cols, method_cols],
            plots_dir / "diagnostic_performance_gap_correlation.png",
            "Diagnostics vs method performance gaps",
        )

    print(f"Saved analysis outputs to {output_dir}")


if __name__ == "__main__":
    main()
