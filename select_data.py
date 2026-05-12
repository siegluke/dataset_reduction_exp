import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets import get_cifar10, plain_tensor_transform
from src.selection import coreset_selection, flatten_dataset, lsh_selection, random_selection
from src.utils import DEFAULT_INDEX_DIR, end_yprov_run, ensure_dir, indices_path, set_seed, start_yprov_run


def parse_args():
    parser = argparse.ArgumentParser(description="Create CIFAR-10 reduced-dataset indices.")
    parser.add_argument("--method", choices=["random", "lsh", "coreset"], required=True)
    parser.add_argument("--reduction_ratio", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument(
        "--lsh_backend",
        choices=["faiss", "random_projection"],
        default="faiss",
        help="LSH backend for --method lsh. FAISS IndexLSH is used by default.",
    )
    parser.add_argument(
        "--require_external_selection",
        action="store_true",
        help="Fail if FAISS or DeepCore are not available instead of using local fallbacks.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    yprov4ml = start_yprov_run("dataset_reduction_select_data", args)
    ensure_dir(args.output_dir)

    dataset = get_cifar10(train=True, transform=plain_tensor_transform())
    total_size = int(round(len(dataset) * args.reduction_ratio))
    embeddings, labels = flatten_dataset(dataset, batch_size=args.batch_size)

    if args.method == "random":
        selected = random_selection(labels, total_size, args.seed)
    elif args.method == "lsh":
        selected = lsh_selection(
            embeddings,
            labels,
            total_size,
            args.seed,
            require_external=args.require_external_selection,
            lsh_backend=args.lsh_backend,
        )
    else:
        selected = coreset_selection(
            embeddings,
            labels,
            total_size,
            args.seed,
            require_external=args.require_external_selection,
        )

    out_path = indices_path(args.method, args.reduction_ratio, args.seed, args.output_dir)
    np.save(out_path, selected)
    pd.DataFrame({"index": selected, "label": labels[selected]}).to_csv(
        out_path.with_suffix(".csv"), index=False
    )
    if yprov4ml is not None:
        yprov4ml.log_metric("selected_samples", len(selected), context="Selection", step=0)
    end_yprov_run(yprov4ml)
    print(f"Saved {len(selected)} selected indices to {out_path}")


if __name__ == "__main__":
    main()
