"""Check and export predictions in the competition submission format."""

from pathlib import Path

import numpy as np

from competition.validation import clip_predictions


SUBMISSION_ROWS = 2931


def write_submission(predictions, path: str | Path) -> Path:
    """Clip to [1, 5] and write predictions in supplied order, without a header."""
    values = np.asarray(predictions, dtype=float)
    if values.ndim != 1 or len(values) != SUBMISSION_ROWS:
        raise ValueError(f"expected exactly {SUBMISSION_ROWS} predictions in a vector")
    if not np.isfinite(values).all():
        raise ValueError("predictions must all be finite")
    values = clip_predictions(values)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(destination, values, fmt="%.17g")
    return destination
