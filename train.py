import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from src.datasets import (
    CIFAR10C_DIR,
    dataset_info,
    get_cifar10c_loaders,
    get_eval_datasets,
    get_holdout_ood_loader,
    get_train_dataset,
    make_loader,
    normalize_dataset_name,
)
from src.metrics import (
    accuracy_from_logits,
    collect_logits_and_features,
    confidence_from_logits,
    expected_calibration_error,
    ood_detection_metrics,
)
from src.models import build_model
from src.utils import (
    DEFAULT_INDEX_DIR,
    end_yprov_run,
    ensure_dir,
    get_device,
    run_id,
    set_seed,
    start_yprov_run,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a classifier on a reduced dataset version.")
    parser.add_argument("--dataset", default="mnist")
    parser.add_argument(
        "--method",
        choices=[
            "full",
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
    parser.add_argument("--reduction_ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output_dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--index_dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--corruption_dir", type=Path, default=CIFAR10C_DIR)
    parser.add_argument("--skip_corruption_eval", action="store_true")
    parser.add_argument("--model", choices=["resnet18", "cnn"], default="resnet18")
    parser.add_argument("--ood_holdout_class", type=int, default=9)
    parser.add_argument("--ood_datasets", nargs="*", default=None)
    parser.add_argument("--skip_ood_eval", action="store_true")
    parser.add_argument("--lr", type=float, default=0.1)
    return parser.parse_args()


def evaluate(model, loader, device):
    logits, labels, _ = collect_logits_and_features(model, loader, device, feature_layers=[])
    return accuracy_from_logits(logits, labels), logits, labels


def checkpoint_path(output_dir, dataset_name, method, reduction_ratio, seed, heldout_class, model_name):
    weights_dir = ensure_dir(Path(output_dir) / "results" / "weights" / dataset_name)
    return weights_dir / (
        f"{method}_ratio{float(reduction_ratio):.2f}_"
        f"seed{int(seed)}_holdout{int(heldout_class)}_{model_name}.pt"
    )


def legacy_noise_checkpoint_path(output_dir, dataset_name, method, reduction_ratio):
    project_dir = Path(output_dir).resolve().parents[1]
    weights_dir = ensure_dir(project_dir / "dataset_reduction_exp" / "weights" / dataset_name)
    return weights_dir / f"{method}_ratio{float(reduction_ratio)}.pt"


def evaluate_corruptions(model, batch_size, seed, device, corruption_dir):
    rows = []
    for corruption, severity, loader in get_cifar10c_loaders(
        batch_size=batch_size,
        seed=seed,
        corruption_dir=corruption_dir,
    ):
        accuracy, _, _ = evaluate(model, loader, device)
        rows.append(
            {
                "corruption": corruption,
                "severity": severity,
                "accuracy": accuracy,
                "corruption_error": 1.0 - accuracy,
            }
        )
    if not rows:
        return float("nan"), rows
    mean_corruption_error = float(pd.DataFrame(rows)["corruption_error"].mean())
    return mean_corruption_error, rows


def evaluate_ood(model, id_confidence, batch_size, seed, device, heldout_class, dataset_name, class_names):
    loader = get_holdout_ood_loader(
        batch_size=batch_size,
        heldout_class=heldout_class,
        seed=seed,
        dataset_name=dataset_name,
    )
    _, ood_logits, _ = evaluate(model, loader, device)
    ood_confidence = confidence_from_logits(ood_logits)
    metrics = ood_detection_metrics(id_confidence, ood_confidence)
    ood_dataset_name = f"{dataset_name}_holdout_{heldout_class}_{class_names[int(heldout_class)]}"
    return metrics["ood_auroc"], metrics["ood_fpr95"], [{"ood_dataset": ood_dataset_name, **metrics}]


def upsert_evaluation(csv_path, row):
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        same_run = (
            (df["reduction_ratio"].astype(float) == float(row["reduction_ratio"]))
            & (df["seed"].astype(int) == int(row["seed"]))
        )
        if "model" in df and "model" in row:
            same_run = same_run & (df["model"].astype(str) == str(row["model"]))
        if "dataset" in df and "dataset" in row:
            same_run = same_run & (df["dataset"].astype(str) == str(row["dataset"]))
        if "ood_holdout_class" in df and "ood_holdout_class" in row:
            same_run = same_run & (df["ood_holdout_class"].astype(int) == int(row["ood_holdout_class"]))
        df = df.loc[~same_run]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df = df.sort_values(["reduction_ratio", "seed"]).reset_index(drop=True)
    df.to_csv(csv_path, index=False)


def main():
    args = parse_args()
    dataset_name = normalize_dataset_name(args.dataset)
    info = dataset_info(dataset_name)
    class_names = info["classes"]
    if args.ood_holdout_class < 0 or args.ood_holdout_class >= len(class_names):
        raise ValueError(f"--ood_holdout_class must be between 0 and {len(class_names) - 1}")
    set_seed(args.seed)
    yprov4ml = start_yprov_run("dataset_reduction_train", args)
    device = get_device()
    output_dir = ensure_dir(args.output_dir)
    results_dir = ensure_dir(output_dir / "results")

    train_dataset = get_train_dataset(
        args.method,
        args.reduction_ratio,
        args.seed,
        args.index_dir,
        heldout_class=args.ood_holdout_class,
        dataset_name=dataset_name,
    )
    _, test_dataset = get_eval_datasets(heldout_class=args.ood_holdout_class, dataset_name=dataset_name)
    train_loader = make_loader(train_dataset, args.batch_size, shuffle=True, seed=args.seed)
    test_loader = make_loader(test_dataset, args.batch_size, shuffle=False, seed=args.seed)

    num_classes = len(class_names) - 1
    model = build_model(num_classes=num_classes, model_name=args.model, in_channels=info["channels"]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    if yprov4ml is not None:
        yprov4ml.log_dataset(f"train_{args.method}_{args.reduction_ratio}", train_loader, context="Training")
        yprov4ml.log_dataset(f"test_{dataset_name}", test_loader, context="Validation")
        yprov4ml.log_model(f"{dataset_name}_{args.model}", model, context="Training")

    rows = []
    losses = []
    for epoch in range(args.epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
            correct += int((logits.argmax(1) == y).sum().item())
            total += x.size(0)
        losses.append(total_loss)
        scheduler.step()

        test_acc, _, _ = evaluate(model, test_loader, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": total_loss / max(total, 1),
            "train_accuracy": correct / max(total, 1),
            "test_accuracy": test_acc,
            "lr": scheduler.get_last_lr()[0],
        }
        rows.append(row)
        if yprov4ml is not None:
            yprov4ml.log_metric("train_loss", row["train_loss"], context="Training", step=epoch + 1)
            yprov4ml.log_metric("train_accuracy", row["train_accuracy"], context="Training", step=epoch + 1)
            yprov4ml.log_metric("test_accuracy", row["test_accuracy"], context="Validation", step=epoch + 1)

    plots_dir = ensure_dir(output_dir / "results" / "plots")
    plt.plot(losses)
    plt.savefig(plots_dir / "losses.png")

    rid = run_id(
        args.method,
        args.reduction_ratio,
        args.seed,
        heldout_class=args.ood_holdout_class,
        model_name=args.model,
        dataset_name=dataset_name,
    )
    logits, labels, _ = collect_logits_and_features(model, test_loader, device, feature_layers=[])
    test_acc = accuracy_from_logits(logits, labels)
    id_confidence = confidence_from_logits(logits)
    mean_confidence = float(id_confidence.mean())
    ece, _ = expected_calibration_error(logits, labels)
    if args.skip_corruption_eval or dataset_name != "cifar10":
        mean_corruption_error, corruption_rows = float("nan"), []
    else:
        mean_corruption_error, corruption_rows = evaluate_corruptions(
            model,
            args.batch_size,
            args.seed,
            device,
            args.corruption_dir,
        )
        if not corruption_rows:
            print(
                "[warning] CIFAR-10-C files were not found; "
                f"skipping corruption evaluation at {args.corruption_dir}"
            )
    if args.skip_ood_eval:
        mean_ood_auroc, mean_ood_fpr95, ood_rows = float("nan"), float("nan"), []
    else:
        mean_ood_auroc, mean_ood_fpr95, ood_rows = evaluate_ood(
            model,
            id_confidence,
            args.batch_size,
            args.seed,
            device,
            args.ood_holdout_class,
            dataset_name,
            class_names,
        )
        if not ood_rows:
            print("[warning] No OoD datasets were available; skipping OoD evaluation.")
    pd.DataFrame(rows).to_csv(results_dir / f"training_log_{rid}.csv", index=False)
    if corruption_rows:
        pd.DataFrame(corruption_rows).to_csv(
            results_dir / f"corruption_log_{rid}.csv",
            index=False,
        )
    if ood_rows:
        pd.DataFrame(ood_rows).to_csv(
            results_dir / f"ood_log_{rid}.csv",
            index=False,
        )
    upsert_evaluation(
        results_dir / f"evaluation_{dataset_name}_{args.method}.csv",
        {
            "dataset": dataset_name,
            "method": args.method,
            "model": args.model,
            "reduction_ratio": float(args.reduction_ratio),
            "seed": int(args.seed),
            "ood_holdout_class": int(args.ood_holdout_class),
            "ood_holdout_class_name": class_names[int(args.ood_holdout_class)],
            "accuracy": test_acc,
            "mean_confidence": mean_confidence,
            "ece": ece,
            "mean_corruption_error": mean_corruption_error,
            "mean_ood_auroc": mean_ood_auroc,
            "mean_ood_fpr95": mean_ood_fpr95,
        },
    )
    ckpt_path = checkpoint_path(
        output_dir,
        dataset_name,
        args.method,
        args.reduction_ratio,
        args.seed,
        args.ood_holdout_class,
        args.model,
    )
    torch.save(model, ckpt_path)
    legacy_ckpt_path = legacy_noise_checkpoint_path(
        output_dir,
        dataset_name,
        args.method,
        args.reduction_ratio,
    )
    torch.save(model, legacy_ckpt_path)
    end_yprov_run(yprov4ml)
    print(
        f"Training complete; test accuracy={test_acc:.4f}; "
        f"saved checkpoint={ckpt_path}; "
        f"saved legacy noise checkpoint={legacy_ckpt_path}; "
        f"updated evaluation_{dataset_name}_{args.method}.csv"
    )


if __name__ == "__main__":
    main()
