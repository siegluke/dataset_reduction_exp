import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_INDEX_DIR = EXPERIMENT_DIR / "data_indices"
DEFAULT_RESULTS_DIR = EXPERIMENT_DIR / "results"
CLASS_NAMES = [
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
]


def ensure_local_yprov4ml():
    """Make scripts prefer the local yprov4ml package when run from repo root."""
    sys.path.insert(0, str(REPO_ROOT))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_id(method, reduction_ratio, seed, heldout_class=None, model_name=None, dataset_name=None):
    parts = []
    if dataset_name is not None:
        parts.append(str(dataset_name).lower())
    parts.extend([f"{method}_ratio{float(reduction_ratio):.2f}", f"seed{seed}"])
    if heldout_class is not None:
        parts.append(f"holdout{int(heldout_class)}")
    if model_name is not None:
        parts.append(str(model_name))
    return "_".join(parts)


def indices_path(method, reduction_ratio, seed, index_dir=DEFAULT_INDEX_DIR, heldout_class=None, dataset_name=None):
    return Path(index_dir) / f"indices_{run_id(method, reduction_ratio, seed, heldout_class=heldout_class, dataset_name=dataset_name)}.npy"


def distilled_data_paths(reduction_ratio, seed, index_dir=DEFAULT_INDEX_DIR, heldout_class=None, dataset_name=None):
    rid = run_id(
        "distillation",
        reduction_ratio,
        seed,
        heldout_class=heldout_class,
        dataset_name=dataset_name,
    )
    base = Path(index_dir)
    return base / f"{rid}_x.pt", base / f"{rid}_y.pt"


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def start_yprov_run(name, args=None):
    """Start a yProv4ML run if the local package is available."""
    ensure_local_yprov4ml()
    try:
        import yprov4ml

        yprov4ml.start_run(
            prov_user_namespace="www.example.org",
            experiment_name=name,
            provenance_save_dir="prov",
            save_after_n_logs=100,
            collect_all_processes=False,
            metrics_file_type="csv",
            use_compressor=False,
        )
        yprov4ml.log_source_code()
        yprov4ml.log_execution_command(cmd="python", path=os.path.basename(sys.argv[0]))
        if args is not None:
            for key, value in vars(args).items():
                if not isinstance(value, (str, int, float, bool, type(None))):
                    value = str(value)
                yprov4ml.log_param(key, value)
        return yprov4ml
    except Exception as exc:
        print(f"[warning] yProv4ML run was not started: {exc}")
        return None


def end_yprov_run(yprov4ml_module):
    if yprov4ml_module is None:
        return
    try:
        yprov4ml_module.end_run(create_graph=False, create_svg=False, crate_ro_crate=False)
    except TypeError:
        yprov4ml_module.end_run()
    except Exception as exc:
        print(f"[warning] yProv4ML run was not closed cleanly: {exc}")
