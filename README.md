# Dataset Reduction Experiment

This folder contains a small, shareable CIFAR-10 experiment for comparing dataset
reduction methods. The pipeline is intentionally simple:

1. select a reduced training subset,
2. train the same 3-layer CNN on each dataset version,
3. evaluate each trained model into one CSV per method at the end of training,
4. generate plots and comparison tables.

The model is defined in `src/models.py`. It is a compact CNN with three
convolutional blocks.

## Project Structure

```text
dataset_reduction_experiment/
├── experiment_config.py        # edit this to choose the experiment grid
├── run_experiments.py          # runs selection, training, evaluation, plots
├── select_data.py              # creates selected CIFAR-10 index files
├── train.py                    # trains the 3-layer CNN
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
        └── coreset.py
```

Generated files are written to:

- `data_indices/`: selected sample indices (`.npy` and `.csv`)
- `results/`: training logs, evaluation CSVs, plots, and comparisons

Local checkpoints are not saved by this experiment folder because yProv4ML
already logs the model/provenance information.

## Setup

```bash
pip install -r requirements.txt
```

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

Available methods:

- `full`: full CIFAR-10 training set, always with `reduction_ratio=1.0`
- `random`: class-balanced random subset
- `lsh`: class-balanced LSH representative subset
- `coreset`: class-balanced k-center coreset subset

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

## Optional Backends

The default code runs without optional external selection libraries.

- Install `faiss-cpu` to use FAISS for LSH.
- Clone `PatrickZH/DeepCore` and add it to `PYTHONPATH` to use DeepCore for
  coreset selection.

Without those libraries, local readable fallbacks are used.
