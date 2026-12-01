"""Six-observation windows built after the original training-only standardization."""

from dataclasses import replace
from typing import Self

import numpy as np
from torch.utils.data import TensorDataset

from src.config import WINDOW_SIZE


def window_end_indices(segments: np.ndarray) -> np.ndarray:
    """Endpoints of complete windows within contiguous segment IDs."""
    ends = np.arange(WINDOW_SIZE - 1, len(segments))
    starts = ends - (WINDOW_SIZE - 1)
    return ends[segments[starts] == segments[ends]]


class ObservationWindows:
    @staticmethod
    def window_segments(groups: np.ndarray) -> np.ndarray:
        """Adjacent observations may share a window only within a continuous segment."""
        return groups

    @classmethod
    def _from_arrays(cls, x, y, groups, fold, **source) -> Self:
        data = super()._from_arrays(x, y, groups, fold, **source)
        partitions = {}
        for name, indices in cls.split_indices(groups, fold).items():
            features, targets = getattr(data, name).tensors
            segments = cls.window_segments(groups[indices])
            ends = window_end_indices(segments)
            if not len(ends):
                raise ValueError(f"No complete continuous windows in {name}")
            windows = features.unfold(0, WINDOW_SIZE, 1).transpose(1, 2)
            partitions[name] = TensorDataset(windows[ends - (WINDOW_SIZE - 1)], targets[ends])
        return replace(data, **partitions)

    def test_endpoints(self) -> TensorDataset:
        """Present the same held-out examples to a single-observation model."""
        windows, targets = self.test.tensors
        return TensorDataset(windows[:, -1], targets)
