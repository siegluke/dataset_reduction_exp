import argparse
import os
import subprocess
import sys
from pathlib import Path

from experiment_config import BATCH_SIZE, EPOCHS, EXPERIMENTS


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EXPERIMENT_DIR.parents[1]
SELECTION_METHODS = {"random", "lsh", "coreset"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run the experiments defined in experiment_config.py. "
            "Edit that file to add/remove methods, ratios, and seeds."
        )
    )
    parser.add_argument("--skip_selection", action="store_true")
    parser.add_argument("--skip_training", action="store_true")
    parser.add_argument("--skip_plots", action="store_true")
    return parser.parse_args()


def script(name):
    return f"test/dataset_reduction_experiment/{name}"


def run(cmd):
    cmd = [str(part) for part in cmd]
    print("\n$", " ".join(cmd))
    env = os.environ.copy()
    env.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    subprocess.run(cmd, cwd=PROJECT_DIR, env=env, check=True)


def validate_experiment(experiment):
    method = experiment["method"]
    ratio = float(experiment["reduction_ratio"])
    if method not in {"full", "random", "lsh", "coreset"}:
        raise ValueError(f"Unsupported method: {method}")
    if method == "full" and ratio != 1.0:
        raise ValueError("The full baseline must use reduction_ratio=1.0.")
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"Invalid reduction_ratio for {method}: {ratio}")


def main():
    args = parse_args()
    for experiment in EXPERIMENTS:
        validate_experiment(experiment)
        method = experiment["method"]
        ratio = float(experiment["reduction_ratio"])
        seeds = experiment.get("seeds", [0])

        for seed in seeds:
            common = ["--method", method, "--reduction_ratio", ratio, "--seed", int(seed)]

            if method in SELECTION_METHODS and ratio < 1.0 and not args.skip_selection:
                run([sys.executable, script("select_data.py"), *common])

            if not args.skip_training:
                run(
                    [
                        sys.executable,
                        script("train.py"),
                        *common,
                        "--epochs",
                        EPOCHS,
                        "--batch_size",
                        BATCH_SIZE,
                    ]
                )

    if not args.skip_plots:
        run([sys.executable, script("analysis_plots.py")])
        run([sys.executable, script("compare_methods.py")])


if __name__ == "__main__":
    main()
