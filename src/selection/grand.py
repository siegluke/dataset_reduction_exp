from types import SimpleNamespace

import numpy as np

from .coreset import _ensure_deepcore_on_path


class DeepCoreSelectionDataset:
    def __init__(self, dataset, labels):
        self.dataset = dataset
        self.targets = np.asarray(labels, dtype=np.int64)
        self.classes = [str(cls) for cls in sorted(np.unique(self.targets).tolist())]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, _ = self.dataset[idx]
        return image, int(self.targets[idx])


def _deepcore_args(dataset_name, labels, batch_size, seed, epochs):
    if dataset_name == "mnist":
        channel, im_size, model = 1, (28, 28), "LeNet"
    else:
        channel, im_size, model = 3, (32, 32), "ResNet18"

    return SimpleNamespace(
        batch=batch_size,
        channel=channel,
        class_names=[str(cls) for cls in sorted(np.unique(labels).tolist())],
        device=None,
        gpu=None,
        im_size=im_size,
        model=model,
        num_classes=len(np.unique(labels)),
        print_freq=20,
        seed=seed,
        selection_batch=batch_size,
        selection_epochs=epochs,
        selection_lr=0.1,
        selection_momentum=0.9,
        selection_nesterov=True,
        selection_optimizer="SGD",
        selection_test_fraction=1.0,
        selection_test_interval=0,
        selection_weight_decay=5e-4,
        workers=0,
    )


def _resize_selection(selected, scores, total_size):
    selected = np.unique(np.asarray(selected, dtype=np.int64))
    if len(selected) == total_size:
        return selected

    if len(selected) > total_size:
        order = np.argsort(scores[selected])[::-1]
        return selected[order[:total_size]]

    all_indices = np.arange(len(scores), dtype=np.int64)
    remaining = np.setdiff1d(all_indices, selected, assume_unique=False)
    fill_order = np.argsort(scores[remaining])[::-1]
    fill = remaining[fill_order[: total_size - len(selected)]]
    return np.concatenate([selected, fill])


def grand_selection(
    dataset,
    labels,
    total_size,
    seed,
    dataset_name="mnist",
    batch_size=128,
    epochs=5,
    repeat=1,
):
    """Select samples using DeepCore GraNd gradient-norm scoring."""
    deepcore_path = _ensure_deepcore_on_path()
    try:
        import torch
        from deepcore.methods.grand import GraNd
    except Exception as exc:
        location = f" Found candidate at {deepcore_path}." if deepcore_path else ""
        raise ImportError(
            "DeepCore is required for GRAND selection. Clone PatrickZH/DeepCore "
            "under external/DeepCore or set DEEPCORE_HOME to its path."
            f"{location} Original error: {exc}"
        ) from exc

    labels = np.asarray(labels, dtype=np.int64)
    classes = sorted(np.unique(labels).tolist())
    remap = {cls: idx for idx, cls in enumerate(classes)}
    remapped_labels = np.asarray([remap[int(label)] for label in labels], dtype=np.int64)
    fraction = total_size / len(remapped_labels)
    args = _deepcore_args(dataset_name, remapped_labels, batch_size, seed, epochs)
    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    selection_dataset = DeepCoreSelectionDataset(dataset, remapped_labels)
    method = GraNd(
        selection_dataset,
        args,
        fraction=fraction,
        random_seed=seed,
        epochs=epochs,
        repeat=repeat,
        balance=True,
    )
    result = method.select()
    selected = _resize_selection(result["indices"], result["scores"], total_size)

    rng = np.random.default_rng(seed)
    rng.shuffle(selected)
    return selected.astype(np.int64)
