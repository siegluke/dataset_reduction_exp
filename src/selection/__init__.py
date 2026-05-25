from .common import class_balanced_counts, flatten_dataset
from .coreset_kmean import coreset_kmean_selection
from .coreset import coreset_selection
from .grand import grand_selection
from .hybrid_2 import hybrid_2_selection
from .hybrid_coreset_lsh import hybrid_coreset_lsh_selection
from .lsh import lsh_selection
from .random import random_selection


def __getattr__(name):
    if name == "dist_selection":
        from .dataset_distillation import dist_selection

        return dist_selection
    raise AttributeError(name)

__all__ = [
    "class_balanced_counts",
    "flatten_dataset",
    "coreset_kmean_selection",
    "coreset_selection",
    "dist_selection",
    "grand_selection",
    "hybrid_2_selection",
    "hybrid_coreset_lsh_selection",
    "lsh_selection",
    "random_selection",
]
