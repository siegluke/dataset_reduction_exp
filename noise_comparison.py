import torch
import torch.nn.functional as F
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset

from experiment_config import BATCH_SIZE, DATASET, MODEL, OOD_HOLDOUT_CLASS
from src.datasets import get_eval_datasets, normalize_dataset_name


DEFAULT_METHODS = ["random", "coreset", "lsh", "hybrid_2", "grand"]

def find_boundary_samples(model, dataloader, device, num_samples=500, tolerance=0.1):
    """
    Identifies samples where the model is highly uncertain (closest to the decision boundary).
    Uncertainty is measured by checking if the top-2 class probabilities are very close.
    """
    model.eval()
    boundary_indices = []
    
    # Temporarily fetch individual samples to trace indices easily
    dataset = dataloader.dataset
    temp_loader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    print("Searching for boundary samples...")
    with torch.no_grad():
        for idx, (image, label) in enumerate(temp_loader):
            image, label = image.to(device), label.to(device)
            output = model(image)
            probs = F.softmax(output, dim=1)
            
            # Get the top 2 highest probabilities
            top2_probs, _ = torch.topk(probs, 2, dim=1)
            prob_diff = top2_probs[:, 0] - top2_probs[:, 1]
            
            # If the difference is smaller than the tolerance, it's on the boundary
            if prob_diff.item() < tolerance:
                boundary_indices.append(idx)
                if len(boundary_indices) >= num_samples:
                    break
                    
    print(f"Found {len(boundary_indices)} boundary samples.")
    if len(boundary_indices) == 0:
        raise ValueError("No boundary samples found. Try increasing the tolerance parameter.")
        
    # Create a clean sub-dataloader containing only boundary samples
    boundary_subset = Subset(dataset, boundary_indices)
    boundary_loader = DataLoader(boundary_subset, batch_size=128, shuffle=False)
    return boundary_loader

def evaluate_noise_robustness(models_dict, boundary_loader, noise_levels, device):
    """
    Evaluates multiple models on boundary samples under progressive Gaussian noise.
    
    models_dict: dict of { 'model_name': trained_pytorch_model }
    """
    results = {name: [] for name in models_dict.keys()}
    
    for name, model in models_dict.items():
        model.to(device)
        model.eval()
        print(f"Evaluating robustness for model: {name}...")
        
        for epsilon in noise_levels:
            correct = 0
            total = 0
            
            with torch.no_grad():
                for images, labels in boundary_loader:
                    images, labels = images.to(device), labels.to(device)
                    
                    # Generate and inject pure Gaussian Noise
                    noise = torch.randn_like(images) * epsilon
                    noisy_images = images + noise
                    # Clamp images to maintain valid pixel range (assuming normalized to [0,1] or similar)
                    noisy_images = torch.clamp(noisy_images, -1.0, 1.0)
                    
                    outputs = model(noisy_images)
                    _, predicted = torch.max(outputs.data, 1)
                    
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            accuracy = correct / total
            results[name].append(accuracy)
            
    return results

def plot_robustness_curves(noise_levels, results_dict, ratio):
    """
    Plots the accuracy decay curves for all evaluated models.
    """
    plt.figure(figsize=(10, 6))
    
    # Distinct markers to make the plot highly scannable and publication-ready
    markers = ['o', 'v', '^', 's', 'D', 'x']
    
    for i, (model_name, accuracies) in enumerate(results_dict.items()):
        marker = markers[i % len(markers)]
        plt.plot(noise_levels, accuracies, label=model_name, marker=marker, linewidth=2,   markersize=6)
        
    plt.title("Decision Boundary Robustness Under Progressive Gaussian Noise", fontsize=14, fontweight='bold')
    plt.xlabel(r"Noise Intensity ($\epsilon$)", fontsize=12)
    plt.ylabel("Accuracy on Boundary Subset", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=11, loc='lower left')
    plt.ylim((0,1.0))
    plt.tight_layout()
    
    # Save the plot for your notes
    plt.savefig(f"decision_boundary_{ratio}.png", dpi=300)
    plt.close()

def parse_args():
    parser = argparse.ArgumentParser(description="Compare checkpoint robustness on boundary samples under noise.")
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--reduction_ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ood_holdout_class", type=int, default=OOD_HOLDOUT_CLASS)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--output_dir", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


def checkpoint_candidates(output_dir, dataset_name, method, reduction_ratio, seed, heldout_class, model_name):
    output_dir = Path(output_dir)
    return [
        output_dir
        / "results"
        / "weights"
        / dataset_name
        / (
            f"{method}_ratio{float(reduction_ratio):.2f}_"
            f"seed{int(seed)}_holdout{int(heldout_class)}_{model_name}.pt"
        ),
        output_dir.parents[1]
        / "dataset_reduction_exp"
        / "weights"
        / dataset_name
        / f"{method}_ratio{float(reduction_ratio)}.pt",
    ]


def load_checkpoint(output_dir, dataset_name, method, reduction_ratio, seed, heldout_class, model_name, device):
    for path in checkpoint_candidates(
        output_dir,
        dataset_name,
        method,
        reduction_ratio,
        seed,
        heldout_class,
        model_name,
    ):
        if path.exists():
            model = torch.load(path, weights_only=False, map_location=device).to(device)
            print(f"Loaded {method} checkpoint: {path}")
            return model
    tried = "\n  ".join(
        str(path)
        for path in checkpoint_candidates(
            output_dir,
            dataset_name,
            method,
            reduction_ratio,
            seed,
            heldout_class,
            model_name,
        )
    )
    raise FileNotFoundError(f"Missing checkpoint for method={method}. Tried:\n  {tried}")


# =====================================================================
# EXAMPLE USAGE BLOCK
# =====================================================================
if __name__ == "__main__":
    args = parse_args()
    dataset_name = normalize_dataset_name(args.dataset)

    # 1. Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_to_test = {}
    for method in args.methods:
        try:
            models_to_test[f"{dataset_name}/{method}"] = load_checkpoint(
                args.output_dir,
                dataset_name,
                method,
                args.reduction_ratio,
                args.seed,
                args.ood_holdout_class,
                args.model,
                device,
            )
        except FileNotFoundError as exc:
            print(f"[warning] {exc}")

    if not models_to_test:
        raise FileNotFoundError("No checkpoints were loaded; cannot run noise comparison.")

    _, test_dataset = get_eval_datasets(
        heldout_class=args.ood_holdout_class,
        dataset_name=dataset_name,
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 4. Define progressive noise parameters
    # Micro-increments allow you to capture sharp vertical drops vs. smooth decays
    noise_steps = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0]
    
    # We use the Full model as the anchor/reference to isolate boundary samples
    anchor_model = next(iter(models_to_test.values()))
    boundary_loader = find_boundary_samples(anchor_model, test_loader, device, num_samples=200, tolerance=0.15)
    # Quantify performance degradation
    decay_results = evaluate_noise_robustness(models_to_test, boundary_loader, noise_steps, device)
    # Plot and save results
    plot_robustness_curves(
        noise_steps,
        decay_results,
        ratio=f"{dataset_name}_ratio{args.reduction_ratio:.2f}_seed{args.seed}",
    )
    
