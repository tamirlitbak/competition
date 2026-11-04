# Netflix rating competition

Predict ratings for *Miss Congeniality* using the course competition data. Performance is measured by RMSE: lower is better. See [COMPETITION.md](COMPETITION.md) for the full instructions and rules.

## Getting started in PyCharm

1. Open `competition` as a project.
2. Select the project interpreter at `.venv/bin/python`. The project requires Python 3.10 or later.
3. In PyCharm's terminal, install the project and test dependencies if they are not installed already:

   ```bash
   .venv/bin/python -m pip install -e '.[dev]'
   ```

4. Place the original competition files in `data/raw/` and leave them unchanged.
5. Run the tests:

   ```bash
   .venv/bin/python -m pytest
   ```

`data/raw/`, `data/processed/`, and the generated experiment and submission folders are kept locally and ignored by Git by default. The virtual environment and local PyCharm settings are also ignored.

## Project structure

- `src/competition/data.py` — helpers for reading numeric tables and handling missing-value markers. We will inspect the actual files before building the full loader and alignment checks.
- `src/competition/features.py` — reserved for feature engineering once we inspect the data.
- `src/competition/validation.py` — RMSE calculation; validation splits will be added later.
- `src/competition/train.py` — reserved for training and model comparisons.
- `src/competition/predict.py` — validates and writes submission files; model prediction will be added later.
- `notebooks/` — exploratory analysis and plots; `configs/` — experiment settings.
- `outputs/experiments/` — local experiment results; `outputs/submissions/` — submission predictions.
- `tests/` — checks using synthetic examples, not competition data.

## Working principles

Use only information permitted by the competition rules. A rating of `0` and a date of `0000` denote missing values. The target movie's rating date is an input; its training rating is the target. Preserve movie-column alignment and test-row order.

Create validation splits from training users only. Fit data-dependent transformations, including imputation and feature selection, inside each training fold. A submission must contain exactly 2,931 finite numbers in the original test order, without a header or index.

This is an initial scaffold: it does not yet contain a trained model or a complete training pipeline. We will inspect the data before implementing those components.
