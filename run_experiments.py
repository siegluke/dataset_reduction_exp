import argparse
from datetime import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

from experiment_config import BATCH_SIZE, DATASET, EPOCHS, EXPERIMENTS, MODEL, OOD_HOLDOUT_CLASS


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EXPERIMENT_DIR.parents[1]
RESULTS_DIR = EXPERIMENT_DIR / "results"
SELECTION_METHODS = {
    "random",
    "lsh",
    "coreset",
    "coreset_kmean",
    "distillation",
    "grand",
    "hybrid_coreset_lsh",
    "hybrid_2",
}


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
    parser.add_argument("--skip_noise_comparison", action="store_true")
    parser.add_argument("--log_file", type=Path, default=None)
    return parser.parse_args()


def script(name):
    return f"test/dataset_reduction_experiment/{name}"


class ExperimentLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", encoding="utf-8")

    def close(self):
        self.file.close()

    def write(self, message=""):
        self.file.write(f"{message}\n")
        self.file.flush()

    def event(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"
        print(line)
        self.write(line)

    def subprocess_line(self, line):
        print(line, end="")
        self.file.write(line)
        self.file.flush()


def default_log_path():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return RESULTS_DIR / f"experiment_run_{timestamp}.log"


def run(cmd, logger):
    cmd = [str(part) for part in cmd]
    logger.event(f"COMMAND start: {' '.join(cmd)}")
    start = time.perf_counter()
    env = os.environ.copy()
    env.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    process = subprocess.Popen(
        cmd,
        cwd=PROJECT_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in process.stdout:
        logger.subprocess_line(line)
    return_code = process.wait()
    elapsed = time.perf_counter() - start
    if return_code != 0:
        logger.event(
            f"COMMAND failed after {elapsed:.1f}s with exit code {return_code}: {' '.join(cmd)}"
        )
        raise subprocess.CalledProcessError(return_code, cmd)
    logger.event(f"COMMAND done in {elapsed:.1f}s: {' '.join(cmd)}")


def experiment_ratios(experiment):
    ratios = experiment["reduction_ratio"]
    if isinstance(ratios, (list, tuple)):
        return [float(ratio) for ratio in ratios]
    return [float(ratios)]


def validate_experiment(experiment):
    method = experiment["method"]
    if method not in {
        "full",
        "random",
        "lsh",
        "coreset",
        "coreset_kmean",
        "distillation",
        "grand",
        "hybrid_coreset_lsh",
        "hybrid_2",
    }:
        raise ValueError(f"Unsupported method: {method}")
    for ratio in experiment_ratios(experiment):
        if method == "full" and ratio != 1.0:
            raise ValueError("The full baseline must use reduction_ratio=1.0.")
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"Invalid reduction_ratio for {method}: {ratio}")


def main():
    args = parse_args()
    logger = ExperimentLogger(args.log_file or default_log_path())
    try:
        logger.event("Dataset reduction experiment started")
        logger.event(f"Log file: {logger.path}")
        logger.event(f"Project dir: {PROJECT_DIR}")
        logger.event(f"Dataset: {DATASET}")
        logger.event(f"Epochs: {EPOCHS}")
        logger.event(f"Batch size: {BATCH_SIZE}")
        logger.event(
            "Flags: "
            f"skip_selection={args.skip_selection}, "
            f"skip_training={args.skip_training}, "
            f"skip_plots={args.skip_plots}, "
            f"skip_noise_comparison={args.skip_noise_comparison}"
        )
        logger.write("")
        logger.write("Configured experiments:")
        for idx, experiment in enumerate(EXPERIMENTS, start=1):
            logger.write(f"  {idx}. {experiment}")
        logger.write("")

        for experiment in EXPERIMENTS:
            validate_experiment(experiment)
            method = experiment["method"]
            seeds = experiment.get("seeds", [0])

            for ratio in experiment_ratios(experiment):
                logger.event(f"Experiment method={method}, reduction_ratio={ratio}, seeds={seeds}")
                for seed in seeds:
                    seed = int(seed)
                    common = [
                        "--method",
                        method,
                        "--dataset",
                        DATASET,
                        "--reduction_ratio",
                        ratio,
                        "--seed",
                        seed,
                        "--ood_holdout_class",
                        OOD_HOLDOUT_CLASS,
                    ]
                    logger.event(f"Run start: method={method}, ratio={ratio}, seed={seed}")

                    if method in SELECTION_METHODS and ratio < 1.0 and not args.skip_selection:
                        logger.event(f"Selection step: method={method}, ratio={ratio}, seed={seed}")
                        run([sys.executable, script("select_data.py"), *common], logger)
                    elif method == "full" or ratio >= 1.0:
                        logger.event("Selection step skipped: full dataset or reduction_ratio >= 1.0")
                    elif args.skip_selection:
                        logger.event("Selection step skipped by --skip_selection")

                    if not args.skip_training:
                        logger.event(f"Training step: method={method}, ratio={ratio}, seed={seed}")
                        run(
                            [
                                sys.executable,
                                script("train.py"),
                                *common,
                                "--epochs",
                                EPOCHS,
                                "--batch_size",
                                BATCH_SIZE,
                                "--model",
                                MODEL,
                            ],
                            logger,
                        )
                    else:
                        logger.event("Training step skipped by --skip_training")

                    logger.event(f"Run done: method={method}, ratio={ratio}, seed={seed}")

        if not args.skip_plots:
            logger.event("Plot and summary step: analysis_plots.py")
            run([sys.executable, script("analysis_plots.py")], logger)
            logger.event("Comparison step: compare_methods.py")
            run([sys.executable, script("compare_methods.py")], logger)
        else:
            logger.event("Plot and comparison steps skipped by --skip_plots")

        if not args.skip_noise_comparison:
            noise_runs = {}
            for experiment in EXPERIMENTS:
                method = experiment["method"]
                for ratio in experiment_ratios(experiment):
                    if ratio >= 1.0:
                        continue
                    for seed in experiment.get("seeds", [0]):
                        noise_runs.setdefault((ratio, int(seed)), []).append(method)

            for (ratio, seed), methods in sorted(noise_runs.items()):
                logger.event(
                    "Noise comparison step: "
                    f"noise_comparison.py dataset={DATASET}, ratio={ratio}, seed={seed}, methods={methods}"
                )
                run(
                    [
                        sys.executable,
                        script("noise_comparison.py"),
                        "--dataset",
                        DATASET,
                        "--reduction_ratio",
                        ratio,
                        "--seed",
                        seed,
                        "--ood_holdout_class",
                        OOD_HOLDOUT_CLASS,
                        "--model",
                        MODEL,
                        "--batch_size",
                        BATCH_SIZE,
                        "--methods",
                        *methods,
                    ],
                    logger,
                )
        else:
            logger.event("Noise comparison step skipped by --skip_noise_comparison")

        logger.event("Dataset reduction experiment completed successfully")
    except Exception as exc:
        logger.event(f"Dataset reduction experiment failed: {exc}")
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
