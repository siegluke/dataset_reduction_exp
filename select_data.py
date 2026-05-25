import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Subset

from src.datasets import dataset_info, get_dataset, normalize_dataset_name, plain_tensor_transform
from src.selection import (
    coreset_kmean_selection,
    coreset_selection,
    dist_selection,
    flatten_dataset,
    grand_selection,
    hybrid_2_selection,
    hybrid_coreset_lsh_selection,
    lsh_selection,
    random_selection,
)
from src.utils import (
    DEFAULT_INDEX_DIR,
    distilled_data_paths,
    end_yprov_run,
    ensure_dir,
    indices_path,
    set_seed,
    start_yprov_run,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Create reduced-dataset indices.")
    parser.add_argument("--dataset", default="mnist")
    parser.add_argument(
        "--method",
        choices=[
            "random",
            "lsh",
            "coreset",
            "coreset_kmean",
            "distillation",
            "grand",
            "hybrid_coreset_lsh",
            "hybrid_2",
        ],
        required=True,
    )
    parser.add_argument("--reduction_ratio", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--grand_epochs", type=int, default=5)
    parser.add_argument("--grand_repeat", type=int, default=1)
    parser.add_argument("--ood_holdout_class", type=int, default=9)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    yprov4ml = start_yprov_run("dataset_reduction_select_data", args)
    ensure_dir(args.output_dir)
    dataset_name = normalize_dataset_name(args.dataset)
    classes = dataset_info(dataset_name)["classes"]
    if args.ood_holdout_class < 0 or args.ood_holdout_class >= len(classes):
        raise ValueError(f"--ood_holdout_class must be between 0 and {len(classes) - 1}")

    dataset = get_dataset(dataset_name, train=True, transform=plain_tensor_transform())
    targets = np.asarray(dataset.targets)
    base_indices = np.flatnonzero(targets != int(args.ood_holdout_class))
    selection_dataset = Subset(dataset, base_indices.tolist())
    total_size = int(round(len(selection_dataset) * args.reduction_ratio))
    embeddings, labels = flatten_dataset(selection_dataset, batch_size=args.batch_size)

    if args.method == "random":
        selected = random_selection(labels, total_size, args.seed)
    elif args.method == "lsh":
        selected = lsh_selection(
            embeddings,
            labels,
            total_size,
            args.seed,
        )
    elif args.method == "distillation":
        selected = dist_selection(
            embeddings,
            labels,
            total_size,
            args.seed,
            distilled_data_paths(
                args.reduction_ratio,
                args.seed,
                args.output_dir,
                heldout_class=args.ood_holdout_class,
                dataset_name=dataset_name,
            ),
            dataset_name=dataset_name,
            heldout_class=args.ood_holdout_class,
        )
    elif args.method == "coreset_kmean":
        selected = coreset_kmean_selection(
            embeddings,
            labels,
            total_size,
            args.seed,
        )
    elif args.method == "grand":
        selected = grand_selection(
            selection_dataset,
            labels,
            total_size,
            args.seed,
            dataset_name=dataset_name,
            batch_size=args.batch_size,
            epochs=args.grand_epochs,
            repeat=args.grand_repeat,
        )
    elif args.method == "hybrid_coreset_lsh":
        selected = hybrid_coreset_lsh_selection(
            embeddings,
            labels,
            total_size,
            args.seed,
        )
    elif args.method == "hybrid_2":
        selected = hybrid_2_selection(
            embeddings,
            labels,
            total_size,
            args.seed,
        )
    else:
        selected = coreset_selection(
            embeddings,
            labels,
            total_size,
            args.seed,
        )

    selected_original_indices = base_indices[selected]
    out_path = indices_path(
        args.method,
        args.reduction_ratio,
        args.seed,
        args.output_dir,
        heldout_class=args.ood_holdout_class,
        dataset_name=dataset_name,
    )
    np.save(out_path, selected_original_indices)
    pd.DataFrame({"index": selected_original_indices, "label": labels[selected]}).to_csv(
        out_path.with_suffix(".csv"), index=False
    )
    if yprov4ml is not None:
        yprov4ml.log_metric("selected_samples", len(selected), context="Selection", step=0)
    end_yprov_run(yprov4ml)
    print(f"Saved {len(selected_original_indices)} selected indices to {out_path}")


if __name__ == "__main__":
    main()
