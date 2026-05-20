import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import argparse
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset

from src.datasets import get_eval_datasets
from src.models import build_model

def find_boundary_samples(model, dataloader, device, num_samples=500, tolerance=0.1):
    """
    Identifies samples where the model is highly uncertain (closest to the decision boundary).
    Uncertainty is measured by checking if the top-2 class probabilities are very close.
    """
    model.eval()
    boundary_indices = []
    all_images = []
    all_labels = []
    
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
    boundary_loader = DataLoader(boundary_subset, batch_size=64, shuffle=False)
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
    plt.xlabel("Noise Intensity ($\epsilon$)", fontsize=12)
    plt.ylabel("Accuracy on Boundary Subset", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=11, loc='lower left')
    plt.ylim((0,1.0))
    plt.tight_layout()
    
    # Save the plot for your notes
    plt.savefig(f"decision_boundary_ratio{ratio}.png", dpi=300)
    plt.show()

def parse_args():
    parser = argparse.ArgumentParser(description="Train a small 3-layer CNN on a CIFAR-10 dataset version.")
    # parser.add_argument("--method", choices=["full", "random", "lsh", "coreset"], required=True)
    parser.add_argument("--reduction_ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()

# =====================================================================
# EXAMPLE USAGE BLOCK
# =====================================================================
if __name__ == "__main__":
    args = parse_args()

    # 1. Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # model_full = build_model(in_channels=1).to(device)
    # model_random = build_model(in_channels=1).to(device)

    # Load your trained weights here:
    # model_full = torch.load(f"dataset_reduction_exp/weights/{args.method}_ratio{1.0}.pt", weights_only=False)
    model_random = torch.load(f"dataset_reduction_exp/weights/mnist/random_ratio{args.reduction_ratio}.pt", weights_only=False).to(device)
    model_coreset = torch.load(f"dataset_reduction_exp/weights/mnist/coreset_ratio{args.reduction_ratio}.pt", weights_only=False).to(device)
    model_lsh = torch.load(f"dataset_reduction_exp/weights/mnist/lsh_ratio{args.reduction_ratio}.pt", weights_only=False).to(device)
    # model_hybrid = torch.load(f"dataset_reduction_exp/weights/hybrid_ratio{args.reduction_ratio}.pt", weights_only=False)
    
    models_to_test = {
        # "mnist/full": model_full,
        "mnist/random": model_random,
        "mnist/coreset": model_coreset,
        "mnist/lsh": model_lsh,
        # "mnist/hybrid_2": model_hybrid
    }
    
    # 3. PLACEHOLDER: Define your test dataloader
    # Ensure this matches your evaluation dataset (e.g., MNIST test set)
    mock_dataset, _ = get_eval_datasets()
    # import random
    # mock_dataset = Subset(mock_dataset, random.sample(range(2000), 200))
    test_loader = DataLoader(mock_dataset, batch_size=64, shuffle=False)
    
    # 4. Define progressive noise parameters
    # Micro-increments allow you to capture sharp vertical drops vs. smooth decays
    noise_steps = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0]
    
    # We use the Full model as the anchor/reference to isolate boundary samples
    boundary_loader = find_boundary_samples(model_random, test_loader, device, num_samples=200, tolerance=0.15)
    # Quantify performance degradation
    decay_results = evaluate_noise_robustness(models_to_test, boundary_loader, noise_steps, device)
    # Plot and save results
    plot_robustness_curves(noise_steps, decay_results, ratio=args.reduction_ratio)
    