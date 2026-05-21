# Dataset Reduction Experiment

This folder contains a small, shareable CIFAR-10 experiment for comparing dataset
reduction methods. The pipeline is intentionally simple:

1. select a reduced training subset,
2. train the same ResNet on each dataset version,
3. evaluate each trained model into one CSV per method at the end of training,
4. generate plots and comparison tables.

The model is defined in `src/models.py`. The default is a CIFAR-sized ResNet-18;
the older compact CNN is still available with `--model cnn`.

## Project Structure

```text
dataset_reduction_experiment/
├── experiment_config.py        # edit this to choose the experiment grid
├── run_experiments.py          # runs selection, training, evaluation, plots
├── select_data.py              # creates selected CIFAR-10 index files
├── train.py                    # trains the CIFAR classifier
├── analysis_plots.py           # creates plots from evaluation CSVs
├── compare_methods.py          # creates comparison CSVs
└── src/
    ├── datasets.py
    ├── metrics.py
    ├── models.py
    ├── utils.py
    └── selection/
        ├── random.py
        ├── lsh.py
        ├── coreset.py
        └── coreset_kmean.py
```

Generated files are written to:

- `data_indices/`: selected sample indices (`.npy` and `.csv`)
- `results/`: training logs, evaluation CSVs, plots, and comparisons

Local checkpoints are not saved by this experiment folder because yProv4ML
already logs the model/provenance information.

## Setup

Run the commands from the folder that contains `dataset_reduction_experiment/`.

```bash
pip install -r requirements.txt
```

This installs the standard Python dependencies and `faiss-cpu`, which is
required by the `lsh` selection method.

DeepCore is not installed from PyPI. The package named `deepcore` on PyPI is not
the research codebase used here. Clone PatrickZH/DeepCore into one of the
supported `external/DeepCore` locations. The most local option is inside this
experiment folder:

```bash
mkdir -p external
git clone https://github.com/PatrickZH/DeepCore external/DeepCore
```

The code automatically looks for DeepCore in:

```text
dataset_reduction_experiment/external/DeepCore
yProvML/yProv4ML/external/DeepCore
<workspace>/external/DeepCore
```

The folder name can also be `deepCore` or `deepcore`.

If DeepCore is somewhere else, set `DEEPCORE_HOME` before running selection:

```bash
export DEEPCORE_HOME=/path/to/DeepCore
```

Mean Corruption Error is computed with CIFAR-10-C when the corruption files are
available. Place the extracted CIFAR-10-C files under:

```text
data/CIFAR-10-C/
├── labels.npy
├── gaussian_noise.npy
├── shot_noise.npy
└── ...
```

If the folder is missing, training still runs and `mean_corruption_error` is
left empty in the evaluation CSV. To use a different location, pass
`--corruption_dir` to `train.py`.

OoD detection is also evaluated at the end of training. The model is trained on
only 9 CIFAR-10 classes; the held-out class is used as out-of-distribution at
test time. The score is maximum softmax confidence: confident predictions on the
9 known CIFAR-10 classes should score higher than predictions on the held-out
class. The evaluation writes AUROC and FPR@95TPR to the method CSV.

## Run Experiments

Edit `dataset_reduction_experiment/experiment_config.py`:

```python
EPOCHS = 10
BATCH_SIZE = 128

EXPERIMENTS = [
    {"method": "full", "reduction_ratio": 1.0, "seeds": [0]},
    {"method": "random", "reduction_ratio": 0.75, "seeds": [0]},
    {"method": "lsh", "reduction_ratio": 0.75, "seeds": [0]},
    {"method": "coreset", "reduction_ratio": 0.75, "seeds": [0]},
]
```

Then run:

```bash
#HSA_OVERRIDE_GFX_VERSION=10.3.0
python3 dataset_reduction_experiment/run_experiments.py
```

Each pipeline run writes a timestamped log file under `results/`, for example:

```text
results/experiment_run_20260514_153000.log
```

The log records the configured experiments, method/ratio/seed, selection and
training steps, commands, command output, durations, skipped steps, and failures.
To choose the log path manually:

```bash
python3 dataset_reduction_experiment/run_experiments.py \
  --log_file results/my_experiment.log
```

Available methods:

- `full`: full CIFAR-10 training set, always with `reduction_ratio=1.0`
- `random`: class-balanced random subset
- `lsh`: class-balanced LSH representative subset
- `coreset`: class-balanced k-center coreset subset
- `coreset_kmean`: class-balanced samples nearest to projected k-means centers

## Add a Selection Method

To add a new dataset-reduction method, use the method name consistently across
selection, training, and the experiment runner. The examples below use
`my_method`; replace it with the actual method name.

### 1. Create the selection implementation

Add a new file under `src/selection/`, for example:

```text
src/selection/my_method.py
```

The selection function must return the selected indices from the original
training dataset as a NumPy array of integers. A typical class-balanced template
is:

```python
import numpy as np

from .common import class_balanced_counts


def my_method_selection(embeddings, labels, total_size, seed):
    rng = np.random.default_rng(seed)
    selected = []

    for cls, count in class_balanced_counts(labels, total_size).items():
        cls_indices = np.where(labels == cls)[0]

        # Replace this with the method-specific selection logic.
        chosen = rng.choice(cls_indices, size=count, replace=False)

        selected.extend(chosen.tolist())

    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)
```

The available inputs are:

- `embeddings`: flattened and normalized CIFAR-10 images, one row per sample
- `labels`: CIFAR-10 labels aligned with `embeddings`
- `total_size`: number of samples requested by `reduction_ratio`
- `seed`: random seed for reproducibility

### 2. Export the method

Edit `src/selection/__init__.py`:

```python
from .my_method import my_method_selection
```

Also add the function name to `__all__`:

```python
"my_method_selection",
```

### 3. Register it in `select_data.py`

Import the new function:

```python
from src.selection import coreset_selection, flatten_dataset, lsh_selection, my_method_selection, random_selection
```

Add the method name to the CLI choices:

```python
parser.add_argument("--method", choices=["random", "lsh", "coreset", "my_method"], required=True)
```

Then call the selection function in `main()`:

```python
elif args.method == "my_method":
    selected = my_method_selection(
        embeddings,
        labels,
        total_size,
        args.seed,
    )
```

`select_data.py` saves the resulting indices automatically under
`data_indices/` using the method name, ratio, and seed.

### 4. Register it in `run_experiments.py`

Add the method to `SELECTION_METHODS`:

```python
SELECTION_METHODS = {"random", "lsh", "coreset", "my_method"}
```

Also add it to the validation set:

```python
if method not in {"full", "random", "lsh", "coreset", "my_method"}:
    raise ValueError(f"Unsupported method: {method}")
```

### 5. Register it in `train.py`

Add the method to the training CLI choices:

```python
parser.add_argument("--method", choices=["full", "random", "lsh", "coreset", "my_method"], required=True)
```

No change is needed in `src/datasets.py`: it loads the selected index file using
the same method name, ratio, and seed.

### 6. Add it to the experiment grid

Edit `experiment_config.py`:

```python
EXPERIMENTS = [
    {"method": "my_method", "reduction_ratio": 0.75, "seeds": [0]},
]
```

Then run the full pipeline:

```bash
python3 dataset_reduction_experiment/run_experiments.py
```

Or run selection and training manually:

```bash
python3 dataset_reduction_experiment/select_data.py \
  --method my_method \
  --reduction_ratio 0.75 \
  --seed 0

python3 dataset_reduction_experiment/train.py \
  --method my_method \
  --reduction_ratio 0.75 \
  --seed 0 \
  --epochs 10 \
  --batch_size 128
```

Useful flags:

```bash
python3 dataset_reduction_experiment/run_experiments.py --skip_selection
python3 dataset_reduction_experiment/run_experiments.py --skip_training
python3 dataset_reduction_experiment/run_experiments.py --skip_plots
```

## Run Steps Manually

Create selected indices:

```bash
python3 dataset_reduction_experiment/select_data.py \
  --method random \
  --reduction_ratio 0.75 \
  --seed 0
```

Train and evaluate:

```bash
python3 dataset_reduction_experiment/train.py \
  --method random \
  --reduction_ratio 0.75 \
  --seed 0 \
  --epochs 10 \
  --batch_size 128
```

At the end of training, `train.py` updates `results/evaluation_random.csv`.
Each row contains:

- `method`
- `reduction_ratio`
- `seed`
- `accuracy`
- `mean_confidence`
- `ece`
- `mean_corruption_error`
- `mean_ood_auroc`
- `mean_ood_fpr95`

If CIFAR-10-C is available, `train.py` also writes one per-corruption file:

```text
results/corruption_log_<method>_ratio<...>_seed<...>.csv
```

This file contains accuracy and corruption error for each corruption type and
severity. `mean_corruption_error` is the average of `1 - accuracy` across all
available corruption/severity pairs.

If OoD datasets are available or can be downloaded by torchvision, `train.py`
also writes:

```text
results/ood_log_<method>_ratio<...>_seed<...>.csv
```

This file contains one row per OoD dataset with:

- `ood_auroc`: higher is better
- `ood_aupr`: higher is better
- `ood_fpr95`: lower is better
- `mean_id_confidence`
- `mean_ood_confidence`

Useful OoD flags:

```bash
python3 dataset_reduction_experiment/train.py ... --ood_holdout_class 9
python3 dataset_reduction_experiment/train.py ... --skip_ood_eval
```

## Plots and Comparisons

Generate plots from all `evaluation_*.csv` files:

```bash
python3 dataset_reduction_experiment/analysis_plots.py
```

Create comparison tables:

```bash
python3 dataset_reduction_experiment/compare_methods.py
```

Outputs:

- `results/summary_evaluation.csv`
- `results/method_comparison.csv`
- `results/method_comparison_aggregate.csv`
- `results/plots/*.png`

## Selection Dependencies

The selection methods intentionally fail if their external backend is missing:

- `lsh` requires `faiss-cpu`, installed by `requirements.txt`.
- `coreset` requires the `PatrickZH/DeepCore` repository. The script looks for
  it automatically at `external/DeepCore`; alternatively set `DEEPCORE_HOME`.
- `coreset_kmean` uses scikit-learn MiniBatchKMeans on random-projected
  embeddings and does not require DeepCore.
