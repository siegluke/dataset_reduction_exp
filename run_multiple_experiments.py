import sys
from pathlib import Path

from scripts.run_grid import main


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = EXPERIMENT_DIR / "multiple_experiment_results"
DEFAULT_INDEX_DIR = EXPERIMENT_DIR / "indices"


def add_default_arg(flag, value):
    if flag not in sys.argv:
        sys.argv.extend([flag, str(value)])


if __name__ == "__main__":
    add_default_arg("--output_dir", DEFAULT_OUTPUT_DIR)
    add_default_arg("--index_dir", DEFAULT_INDEX_DIR)
    main()
