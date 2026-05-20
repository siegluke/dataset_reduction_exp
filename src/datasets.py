import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10, MNIST

from .utils import DATA_DIR, DEFAULT_INDEX_DIR, indices_path


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

MNIST_MEAN = (0.5)
MNIST_STD = (0.5)

def plain_tensor_transform():
    return transforms.ToTensor()

def train_transform():
    if "cifar10" in str(DEFAULT_INDEX_DIR): 
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )
    elif "mnist" in str(DEFAULT_INDEX_DIR): 
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(MNIST_MEAN, MNIST_STD),
            ]
        )
    else: 
        return plain_tensor_transform()

def eval_transform(ds="cifar10"):
    if "cifar10" in str(DEFAULT_INDEX_DIR): 
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )
    elif "mnist" in str(DEFAULT_INDEX_DIR): 
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(MNIST_MEAN, MNIST_STD),
            ]
        )
    else: 
        return plain_tensor_transform()



def get_cifar10(train, transform=None, download=True):
    return CIFAR10(DATA_DIR, train=train, download=download, transform=transform)

def get_mnist(train, transform=None, download=True):
    return MNIST(DATA_DIR, train=train, download=download, transform=transform)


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
    if "mnist" in str(DEFAULT_INDEX_DIR): 
        dataset = get_mnist(train=True, transform=train_transform())
    else: 
        dataset = get_cifar10(train=True, transform=train_transform())
    selected = get_selected_indices(method, reduction_ratio, seed, index_dir)
    return dataset if selected is None else Subset(dataset, selected.tolist())


def get_eval_datasets():
    if "mnist" in str(DEFAULT_INDEX_DIR): 
        return (
            get_mnist(train=True, transform=eval_transform()),
            get_mnist(train=False, transform=eval_transform()),
        )
    else: 
        return (
            get_cifar10(train=True, transform=eval_transform()),
            get_cifar10(train=False, transform=eval_transform()),
        )
