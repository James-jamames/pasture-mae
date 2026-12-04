"""Convenience entry point for the pasture point-classifier project.

The pipeline lives in numbered scripts:

    uv run python 00_download_data.py        # optional: fetch tiles and points
    uv run python 01_generate_chips.py      # 5x5 chips around each point
    uv run python 02_train_classifier.py    # train one model
    uv run python 03_run_experiments.py     # hyperparameter comparison

Run this file to print that summary.
"""


def main() -> None:
    print(__doc__)


if __name__ == "__main__":
    main()
