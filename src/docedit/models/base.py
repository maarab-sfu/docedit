"""What every detector offers to ``evaluate.py``.

A detector works in two steps, so the slow CPU work runs in parallel workers:

1. ``preparer()`` returns a picklable function that turns one damaged RGB page
   into a float32 array (resizing and normalization). It runs in worker
   processes.
2. ``score_prepared(batch)`` scores a stacked batch of those arrays and returns
   one float per page, higher meaning more likely edited.

Damage is applied before ``preparer`` sees a page, so a detector never knows
which condition it is scored on.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image

Preparer = Callable[[Image.Image], np.ndarray]


@runtime_checkable
class Detector(Protocol):
    name: str  # short id used in result file names
    batch_size: int

    def describe(self) -> dict:
        """Facts to record with every score: weights, hashes, preprocessing."""
        ...

    def preparer(self) -> Preparer: ...

    def score_prepared(self, batch: np.ndarray) -> np.ndarray: ...


def score_images(det: Detector, images: list[Image.Image]) -> np.ndarray:
    """Score PIL images in one process. For tests and small jobs."""
    if not images:
        return np.zeros(0, dtype=np.float64)
    prep = det.preparer()
    return det.score_prepared(np.stack([prep(im) for im in images]))
