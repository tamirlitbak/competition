import numpy as np
import pandas as pd
import pytest

from competition.data import dates_to_missing, ratings_to_missing, read_numeric_table
from competition.predict import write_submission
from competition.validation import rmse


def test_read_and_convert_missing_markers(tmp_path):
    source = tmp_path / "values.txt"
    source.write_text("1\t0\n5\t3\n")
    raw = read_numeric_table(source)
    ratings = ratings_to_missing(raw)
    assert raw.iloc[0, 1] == 0  # The original is not changed.
    assert pd.isna(ratings.iloc[0, 1])
    assert ratings.iloc[1, 0] == 5
    assert pd.isna(dates_to_missing(pd.DataFrame([[0, 42]])).iloc[0, 0])


def test_rmse_and_invalid_inputs():
    assert rmse([1, 3], [2, 3]) == pytest.approx(2 ** -0.5)
    for actual, predicted in [([1], [1, 2]), ([], []), ([1], [float("nan")])]:
        with pytest.raises(ValueError):
            rmse(actual, predicted)


def test_submission_output_and_validation(tmp_path):
    predictions = np.linspace(1, 5, 2931)
    destination = write_submission(predictions, tmp_path / "submission.txt")
    lines = destination.read_text().splitlines()
    assert len(lines) == 2931
    assert np.allclose(np.array([float(line) for line in lines]), predictions)
    with pytest.raises(ValueError):
        write_submission(predictions[:-1], tmp_path / "short.txt")
    predictions[0] = np.inf
    with pytest.raises(ValueError):
        write_submission(predictions, tmp_path / "invalid.txt")
    assert not (tmp_path / "invalid.txt").exists()
