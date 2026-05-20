import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from src.datasets import get_eval_datasets, get_train_dataset, make_loader
from src.metrics import (
    accuracy_from_logits,
    collect_logits_and_features,
    confidence_from_logits,
    expected_calibration_error,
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
    parser = argparse.ArgumentParser(description="Train a small 3-layer CNN on a CIFAR-10 dataset version.")
    parser.add_argument("--method", choices=["full", "random", "lsh", "coreset"], required=True)
    parser.add_argument("--reduction_ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output_dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--index_dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--lr", type=float, default=0.001)
    return parser.parse_args()


def evaluate(model, loader, device):
    logits, labels, _ = collect_logits_and_features(model, loader, device, feature_layers=[])
    return accuracy_from_logits(logits, labels), logits, labels


def upsert_evaluation(csv_path, row):
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        same_run = (
            (df["reduction_ratio"].astype(float) == float(row["reduction_ratio"]))
            & (df["seed"].astype(int) == int(row["seed"]))
        )
        df = df.loc[~same_run]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df = df.sort_values(["reduction_ratio", "seed"]).reset_index(drop=True)
    df.to_csv(csv_path, index=False)


def main():
    args = parse_args()
    set_seed(args.seed)
    yprov4ml = start_yprov_run("dataset_reduction_train", args)
    device = get_device()
    output_dir = ensure_dir(args.output_dir)
    results_dir = ensure_dir(output_dir / "results")

    train_dataset = get_train_dataset(args.method, args.reduction_ratio, args.seed, args.index_dir)
    _, test_dataset = get_eval_datasets()
    train_loader = make_loader(train_dataset, args.batch_size, shuffle=True, seed=args.seed)
    test_loader = make_loader(test_dataset, args.batch_size, shuffle=False, seed=args.seed)

    model = build_model(in_channels=1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    if yprov4ml is not None:
        yprov4ml.log_dataset(f"train_{args.method}_{args.reduction_ratio}", train_loader, context="Training")
        yprov4ml.log_dataset("test_cifar10", test_loader, context="Validation")
        yprov4ml.log_model("cifar_3_layer_cnn", model, context="Training")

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

    import matplotlib.pyplot as plt
    plt.plot(losses)
    plt.savefig("losses.png")

    rid = run_id(args.method, args.reduction_ratio, args.seed)
    logits, labels, _ = collect_logits_and_features(model, test_loader, device, feature_layers=[])
    test_acc = accuracy_from_logits(logits, labels)
    mean_confidence = float(confidence_from_logits(logits).mean())
    ece, _ = expected_calibration_error(logits, labels)
    pd.DataFrame(rows).to_csv(results_dir / f"training_log_{rid}.csv", index=False)
    upsert_evaluation(
        results_dir / f"evaluation_{args.method}.csv",
        {
            "method": args.method,
            "reduction_ratio": float(args.reduction_ratio),
            "seed": int(args.seed),
            "accuracy": test_acc,
            "mean_confidence": mean_confidence,
            "ece": ece,
        },
    )
    torch.save(model, f"dataset_reduction_exp/weights/{args.method}_ratio{args.reduction_ratio}.pt")
    end_yprov_run(yprov4ml)
    print(f"Training complete; test accuracy={test_acc:.4f}; updated evaluation_{args.method}.csv")


if __name__ == "__main__":
    main()
