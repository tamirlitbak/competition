"""Helpers for inspecting numeric competition tables.

The actual files must be inspected before relying on header and shape assumptions.
"""

from pathlib import Path

import pandas as pd


def read_numeric_table(path: str | Path) -> pd.DataFrame:
    """Read a headerless, tab-delimited numeric table, preserving row order."""
    frame = pd.read_csv(path, sep="\t", header=None)
    return frame.apply(pd.to_numeric, errors="raise")


def ratings_to_missing(ratings: pd.DataFrame) -> pd.DataFrame:
    """Replace the competition's zero rating marker with missing values."""
    return ratings.mask(ratings == 0)


def dates_to_missing(dates: pd.DataFrame) -> pd.DataFrame:
    """Replace numeric zero (the 0000 date marker) with missing values."""
    return dates.mask(dates == 0)
