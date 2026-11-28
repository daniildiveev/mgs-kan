"""Six-observation windows built after the original training-only standardization."""

from dataclasses import replace
from typing import Self

import numpy as np
from torch.utils.data import TensorDataset

from src.config import WINDOW_SIZE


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
            length = WINDOW_SIZE
            starts = np.arange(max(0, len(segments) - length + 1))
            ends = starts + length - 1
            continuous = segments[starts] == segments[ends]
            if not continuous.any():
                raise ValueError(f"No complete continuous windows in {name}")
            windows = features.unfold(0, length, 1).transpose(1, 2)
            partitions[name] = TensorDataset(windows[starts[continuous]], targets[ends[continuous]])
        return replace(data, **partitions)

    def test_endpoints(self) -> TensorDataset:
        """Present the same held-out examples to a single-observation model."""
        windows, targets = self.test.tensors
        return TensorDataset(windows[:, -1], targets)
