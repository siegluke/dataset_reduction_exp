import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from .utils import DATA_DIR, DEFAULT_INDEX_DIR, indices_path


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def train_transform():
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def eval_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def plain_tensor_transform():
    return transforms.ToTensor()


def get_cifar10(train, transform=None, download=True):
    return CIFAR10(DATA_DIR, train=train, download=download, transform=transform)


def make_loader(dataset, batch_size, shuffle=False, seed=0, num_workers=2):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator if shuffle else None,
    )


def get_selected_indices(method, reduction_ratio, seed, index_dir=DEFAULT_INDEX_DIR):
    if method == "full" or float(reduction_ratio) >= 1.0:
        return None
    path = indices_path(method, reduction_ratio, seed, index_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing selected indices: {path}. Run select_data.py first."
        )
    return np.load(path)


def get_train_dataset(method, reduction_ratio, seed, index_dir=DEFAULT_INDEX_DIR):
    if method == "distillation": 
        X = torch.load(f"dataset_reduction_exp/data_indices/MNIST_distilled_x.pt")
        y = torch.load(f"dataset_reduction_exp/data_indices/MNIST_distilled_y.pt")
        return TensorDataset(X, y)
    else: 
        dataset = get_cifar10(train=True, transform=train_transform())
        selected = get_selected_indices(method, reduction_ratio, seed, index_dir)
        return dataset if selected is None else Subset(dataset, selected.tolist())


def get_eval_datasets(method=None):
    if method == "distillation": 
        X = torch.load(f"dataset_reduction_exp/data_indices/MNIST_distilled_x.pt")
        y = torch.load(f"dataset_reduction_exp/data_indices/MNIST_distilled_y.pt")
        d = TensorDataset(X, y)
        d = Subset(d, range(200))
        return (d, d)
    else: 
        return (
            get_cifar10(train=True, transform=eval_transform()),
            get_cifar10(train=False, transform=eval_transform()),
        )
