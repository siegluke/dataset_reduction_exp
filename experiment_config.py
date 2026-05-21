"""Edit this file to choose which experiments run.

Each experiment is a dictionary with:
- method: full, random, lsh, coreset, coreset_kmean, distillation,
  hybrid_coreset_lsh, or hybrid_2
- reduction_ratio: 1.0 uses the full training set; lower values use selection
- seeds: one or more random seeds for repeated runs
"""


EPOCHS = 10
BATCH_SIZE = 128
DATASET = "mnist" #cifar10, mnist
MODEL = "cnn"
OOD_HOLDOUT_CLASS = 9

EXPERIMENTS = [
    {"method": "distillation", "reduction_ratio": 0.75, "seeds": [0, 11, 42]},
    #{"method": "coreset_kmean", "reduction_ratio": 0.5, "seeds": [0, 11, 42]},
    #{"method": "coreset_kmean", "reduction_ratio": 0.25, "seeds": [0, 11, 42]},
]

"""{"method": "full", "reduction_ratio": 1.0, "seeds": [0]},
    {"method": "random", "reduction_ratio": 0.75, "seeds": [0]},
    {"method": "lsh", "reduction_ratio": 0.75, "seeds": [0]},
    {"method": "coreset", "reduction_ratio": 0.75, "seeds": [0]},
    {"method": "random", "reduction_ratio": 0.5, "seeds": [0]},
    {"method": "lsh", "reduction_ratio": 0.5, "seeds": [0]},
    {"method": "coreset", "reduction_ratio": 0.5, "seeds": [0]},
    {"method": "random", "reduction_ratio": 0.25, "seeds": [0]},
    {"method": "lsh", "reduction_ratio": 0.25, "seeds": [0]},
    {"method": "coreset", "reduction_ratio": 0.25, "seeds": [0]},
    {"method": "full", "reduction_ratio": 1.0, "seeds": [42]},
    {"method": "random", "reduction_ratio": 0.75, "seeds": [42]},
    {"method": "lsh", "reduction_ratio": 0.75, "seeds": [42]},
    {"method": "coreset", "reduction_ratio": 0.75, "seeds": [42]},
    {"method": "random", "reduction_ratio": 0.5, "seeds": [42]},
    {"method": "lsh", "reduction_ratio": 0.5, "seeds": [42]},
    {"method": "coreset", "reduction_ratio": 0.5, "seeds": [42]},
    {"method": "random", "reduction_ratio": 0.25, "seeds": [42]},
    {"method": "lsh", "reduction_ratio": 0.25, "seeds": [42]},
    {"method": "coreset", "reduction_ratio": 0.25, "seeds": [42]},
    {"method": "full", "reduction_ratio": 1.0, "seeds": [11]},
    {"method": "random", "reduction_ratio": 0.75, "seeds": [11]},
    {"method": "lsh", "reduction_ratio": 0.75, "seeds": [11]},
    {"method": "coreset", "reduction_ratio": 0.75, "seeds": [11]},
    {"method": "random", "reduction_ratio": 0.5, "seeds": [11]},
    {"method": "lsh", "reduction_ratio": 0.5, "seeds": [11]},
    {"method": "coreset", "reduction_ratio": 0.5, "seeds": [11]},
    {"method": "random", "reduction_ratio": 0.25, "seeds": [11]},
    {"method": "lsh", "reduction_ratio": 0.25, "seeds": [11]},
    {"method": "coreset", "reduction_ratio": 0.25, "seeds": [11]},
    {"method": "distillation", "reduction_ratio": 0.75, "seeds": [0]},
    {"method": "hybrid_coreset_lsh", "reduction_ratio": 0.75, "seeds": [0]},
    {"method": "hybrid_coreset_lsh", "reduction_ratio": 0.5, "seeds": [0]},
    {"method": "hybrid_coreset_lsh", "reduction_ratio": 0.25, "seeds": [0]},
    {"method": "hybrid_coreset_lsh", "reduction_ratio": 0.75, "seeds": [42]},
    {"method": "hybrid_coreset_lsh", "reduction_ratio": 0.5, "seeds": [42]},
    {"method": "hybrid_coreset_lsh", "reduction_ratio": 0.25, "seeds": [42]},
    {"method": "hybrid_coreset_lsh", "reduction_ratio": 0.75, "seeds": [11]},
    {"method": "hybrid_coreset_lsh", "reduction_ratio": 0.5, "seeds": [11]},
    {"method": "hybrid_coreset_lsh", "reduction_ratio": 0.25, "seeds": [11]},
    {"method": "hybrid_2", "reduction_ratio": 0.75, "seeds": [0]},
    {"method": "hybrid_2", "reduction_ratio": 0.5, "seeds": [0]},
    {"method": "hybrid_2", "reduction_ratio": 0.25, "seeds": [0]},
    {"method": "hybrid_2", "reduction_ratio": 0.75, "seeds": [42]},
    {"method": "hybrid_2", "reduction_ratio": 0.5, "seeds": [42]},
    {"method": "hybrid_2", "reduction_ratio": 0.25, "seeds": [42]},
    {"method": "hybrid_2", "reduction_ratio": 0.75, "seeds": [11]},
    {"method": "hybrid_2", "reduction_ratio": 0.5, "seeds": [11]},
    {"method": "hybrid_2", "reduction_ratio": 0.25, "seeds": [11]},"""
