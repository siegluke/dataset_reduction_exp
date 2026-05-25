from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, MNIST, SVHN

from .utils import DATA_DIR, DEFAULT_INDEX_DIR, distilled_data_paths, indices_path


CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)
CIFAR10C_DIR = DATA_DIR / "CIFAR-10-C"
CIFAR10C_CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]
OOD_DATASETS = ["cifar100", "svhn"]
MNIST_CLASSES = tuple(str(idx) for idx in range(10))
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)
COLORIZED_MNIST_DIR = DATA_DIR / "colorized_mnist"
COLORIZED_MNIST_URLS = {
    "training.h5": "https://github.com/jayaneetha/colorized-MNIST/raw/master/training.h5",
    "testing.h5": "https://github.com/jayaneetha/colorized-MNIST/raw/master/testing.h5",
}
COLORIZED_MNIST_MEAN = (0.5, 0.5, 0.5)
COLORIZED_MNIST_STD = (0.5, 0.5, 0.5)

DATASET_CONFIGS = {
    "cifar10": {
        "classes": CIFAR10_CLASSES,
        "mean": CIFAR10_MEAN,
        "std": CIFAR10_STD,
        "channels": 3,
        "image_size": 32,
    },
    "mnist": {
        "classes": MNIST_CLASSES,
        "mean": MNIST_MEAN,
        "std": MNIST_STD,
        "channels": 1,
        "image_size": 28,
    },
    "colorizedmnist": {
        "classes": MNIST_CLASSES,
        "mean": COLORIZED_MNIST_MEAN,
        "std": COLORIZED_MNIST_STD,
        "channels": 3,
        "image_size": 28,
    },
    "svhn": {
        "classes": MNIST_CLASSES,
        "mean": SVHN_MEAN,
        "std": SVHN_STD,
        "channels": 3,
        "image_size": 32,
    },
}


def normalize_dataset_name(dataset_name):
    normalized_name = str(dataset_name).lower().replace("-", "").replace("_", "")
    if normalized_name not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose one of {sorted(DATASET_CONFIGS)}")
    return normalized_name


def dataset_info(dataset_name):
    return DATASET_CONFIGS[normalize_dataset_name(dataset_name)]


def train_transform(dataset_name="cifar10"):
    info = dataset_info(dataset_name)
    transform_steps = [transforms.RandomCrop(info["image_size"], padding=4)]
    if normalize_dataset_name(dataset_name) == "cifar10":
        transform_steps.append(transforms.RandomHorizontalFlip())
    transform_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(info["mean"], info["std"]),
        ]
    )
    return transforms.Compose(transform_steps)


def eval_transform(dataset_name="cifar10"):
    info = dataset_info(dataset_name)
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(info["mean"], info["std"]),
        ]
    )


def plain_tensor_transform():
    return transforms.ToTensor()


def get_cifar10(train, transform=None, download=True):
    return CIFAR10(DATA_DIR, train=train, download=download, transform=transform)


def get_dataset(dataset_name, train, transform=None, download=True):
    normalized_name = normalize_dataset_name(dataset_name)
    if normalized_name == "cifar10":
        return CIFAR10(DATA_DIR, train=train, download=download, transform=transform)
    if normalized_name == "mnist":
        return MNIST(DATA_DIR, train=train, download=download, transform=transform)
    if normalized_name == "colorizedmnist":
        return ColorizedMNIST(COLORIZED_MNIST_DIR, train=train, transform=transform, download=download)
    if normalized_name == "svhn":
        return SVHN(DATA_DIR / "svhn", split="train" if train else "test", download=download, transform=transform)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def dataset_targets(dataset):
    if isinstance(dataset, Subset):
        base_targets = dataset_targets(dataset.dataset)
        return np.asarray(base_targets)[np.asarray(dataset.indices)]
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets)
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels)
    raise AttributeError(f"Dataset {type(dataset).__name__} does not expose targets or labels.")


class ClassSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, label_map=None):
        self.dataset = dataset
        self.indices = list(indices)
        self.label_map = label_map

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, label = self.dataset[self.indices[idx]]
        label = int(label)
        if self.label_map is not None:
            label = self.label_map[label]
        return image, label


class CIFAR10CDataset(torch.utils.data.Dataset):
    def __init__(self, corruption_path, labels_path, severity, transform=None):
        self.data = np.load(corruption_path, mmap_mode="r")
        self.labels = np.load(labels_path)
        self.transform = transform
        start = (int(severity) - 1) * 10_000
        end = int(severity) * 10_000
        self.indices = np.arange(start, end)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        data_idx = self.indices[idx]
        image = Image.fromarray(self.data[data_idx])
        label = int(self.labels[data_idx % len(self.labels)])
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class ColorizedMNIST(torch.utils.data.Dataset):
    def __init__(self, root=COLORIZED_MNIST_DIR, train=True, transform=None, download=True):
        self.root = Path(root)
        self.train = bool(train)
        self.transform = transform
        self.filename = "training.h5" if self.train else "testing.h5"
        self.path = self.root / self.filename
        if download:
            self._download()
        if not self.path.exists():
            raise FileNotFoundError(
                f"Missing Colorized MNIST file: {self.path}. "
                "Download it from https://github.com/jayaneetha/colorized-MNIST "
                "or rerun with download=True."
            )
        self.data, self.targets = self._load_h5(self.path)

    def _download(self):
        self.root.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            return
        url = COLORIZED_MNIST_URLS[self.filename]
        print(f"Downloading Colorized MNIST {self.filename} from {url}")
        urlretrieve(url, self.path)

    @staticmethod
    def _load_h5(path):
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("Colorized MNIST requires h5py. Install it with `pip install h5py`.") from exc

        with h5py.File(path, "r") as handle:
            arrays = {key: np.asarray(handle[key]) for key in handle.keys()}

        image_keys = ("images", "image", "x", "X", "data", "features")
        label_keys = ("labels", "label", "y", "Y", "targets", "target")
        image_key = next((key for key in image_keys if key in arrays), None)
        label_key = next((key for key in label_keys if key in arrays), None)
        if image_key is None or label_key is None:
            candidates = sorted(arrays.items(), key=lambda item: np.asarray(item[1]).ndim, reverse=True)
            if len(candidates) < 2:
                raise ValueError(f"Could not infer image/label datasets in {path}. Found keys: {list(arrays)}")
            image_key = image_key or candidates[0][0]
            label_key = label_key or candidates[-1][0]

        data = np.asarray(arrays[image_key])
        targets = np.asarray(arrays[label_key])
        if targets.ndim > 1:
            targets = targets.argmax(axis=1)
        targets = targets.astype(np.int64).reshape(-1)

        if data.ndim != 4:
            raise ValueError(f"Expected 4D image data in {path}, got shape {data.shape}")
        if data.shape[1] in (1, 3) and data.shape[-1] not in (1, 3):
            data = np.transpose(data, (0, 2, 3, 1))
        if data.shape[-1] == 1:
            data = np.repeat(data, 3, axis=-1)
        if data.dtype != np.uint8:
            data = data.astype(np.float32)
            if data.max() <= 1.0:
                data = data * 255.0
            data = np.clip(data, 0, 255).astype(np.uint8)
        return data, targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        image = Image.fromarray(self.data[idx])
        label = int(self.targets[idx])
        if self.transform is not None:
            image = self.transform(image)
        return image, label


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


def get_selected_indices(method, reduction_ratio, seed, index_dir=DEFAULT_INDEX_DIR, heldout_class=None, dataset_name="cifar10"):
    if method == "full" or float(reduction_ratio) >= 1.0:
        return None
    path = indices_path(
        method,
        reduction_ratio,
        seed,
        index_dir,
        heldout_class=heldout_class,
        dataset_name=dataset_name,
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Missing selected indices: {path}. Run select_data.py first."
        )
    return np.load(path)


def _class_filtered_dataset(dataset, indices=None, heldout_class=None, remap_labels=True, dataset_name="cifar10"):
    source_indices = np.arange(len(dataset)) if indices is None else np.asarray(indices)
    if heldout_class is None:
        return dataset if indices is None else Subset(dataset, source_indices.tolist())

    heldout_class = int(heldout_class)
    targets = dataset_targets(dataset)
    kept_indices = source_indices[targets[source_indices] != heldout_class]
    label_map = None
    if remap_labels:
        kept_classes = [cls for cls in range(len(dataset_info(dataset_name)["classes"])) if cls != heldout_class]
        label_map = {cls: idx for idx, cls in enumerate(kept_classes)}
    return ClassSubset(dataset, kept_indices.tolist(), label_map=label_map)


def _single_class_dataset(dataset, class_id):
    targets = dataset_targets(dataset)
    indices = np.flatnonzero(targets == int(class_id))
    return ClassSubset(dataset, indices.tolist(), label_map=None)


def get_train_dataset(method, reduction_ratio, seed, index_dir=DEFAULT_INDEX_DIR, heldout_class=None, dataset_name="cifar10"):
    if method == "distillation":
        x_path, y_path = distilled_data_paths(
            reduction_ratio,
            seed,
            index_dir,
            heldout_class=heldout_class,
            dataset_name=dataset_name,
        )
        return TensorDataset(torch.load(x_path), torch.load(y_path))

    dataset = get_dataset(dataset_name, train=True, transform=train_transform(dataset_name))
    selected = get_selected_indices(
        method,
        reduction_ratio,
        seed,
        index_dir,
        heldout_class=heldout_class,
        dataset_name=dataset_name,
    )
    return _class_filtered_dataset(
        dataset,
        selected,
        heldout_class=heldout_class,
        remap_labels=True,
        dataset_name=dataset_name,
    )


def get_eval_datasets(heldout_class=None, dataset_name="cifar10"):
    train_dataset = get_dataset(dataset_name, train=True, transform=eval_transform(dataset_name))
    test_dataset = get_dataset(dataset_name, train=False, transform=eval_transform(dataset_name))
    if heldout_class is None:
        return train_dataset, test_dataset
    return (
        _class_filtered_dataset(train_dataset, heldout_class=heldout_class, remap_labels=True, dataset_name=dataset_name),
        _class_filtered_dataset(test_dataset, heldout_class=heldout_class, remap_labels=True, dataset_name=dataset_name),
    )


def get_holdout_ood_loader(batch_size, heldout_class, seed=0, dataset_name="cifar10"):
    dataset = get_dataset(dataset_name, train=False, transform=eval_transform(dataset_name))
    ood_dataset = _single_class_dataset(dataset, heldout_class)
    return make_loader(ood_dataset, batch_size, shuffle=False, seed=seed)


def get_cifar10_holdout_ood_loader(batch_size, heldout_class, seed=0):
    return get_holdout_ood_loader(batch_size, heldout_class, seed=seed, dataset_name="cifar10")


def get_cifar10c_loaders(
    batch_size,
    seed=0,
    corruption_dir=CIFAR10C_DIR,
    corruptions=None,
    severities=(1, 2, 3, 4, 5),
):
    corruption_dir = Path(corruption_dir)
    labels_path = corruption_dir / "labels.npy"
    if not labels_path.exists():
        return []

    loaders = []
    for corruption in corruptions or CIFAR10C_CORRUPTIONS:
        corruption_path = corruption_dir / f"{corruption}.npy"
        if not corruption_path.exists():
            continue
        for severity in severities:
            dataset = CIFAR10CDataset(
                corruption_path,
                labels_path,
                severity=severity,
                transform=eval_transform("cifar10"),
            )
            loaders.append(
                (
                    corruption,
                    int(severity),
                    make_loader(dataset, batch_size, shuffle=False, seed=seed),
                )
            )
    return loaders


def get_ood_loaders(batch_size, seed=0, dataset_names=None, download=True):
    loaders = []
    for name in dataset_names or OOD_DATASETS:
        normalized_name = name.lower()
        try:
            if normalized_name == "cifar100":
                dataset = CIFAR100(
                    DATA_DIR,
                    train=False,
                    transform=eval_transform("cifar10"),
                    download=download,
                )
            elif normalized_name == "svhn":
                dataset = SVHN(
                    DATA_DIR / "svhn",
                    split="test",
                    transform=eval_transform("cifar10"),
                    download=download,
                )
            else:
                raise ValueError(f"Unsupported OoD dataset: {name}")
        except Exception as exc:
            print(f"[warning] Skipping OoD dataset {name}: {exc}")
            continue
        loaders.append((normalized_name, make_loader(dataset, batch_size, shuffle=False, seed=seed)))
    return loaders
