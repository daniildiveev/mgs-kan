from collections import Counter

import numpy as np
import pytest
import torch

pytest.importorskip("mlflow")

from src.config import ModelSettings, ResourceSettings
from src.data import dataset_class
from src.data.appliances import AppliancesDataset, AppliancesWindows
from src.experiments.search import ValidationGrid
from src.models import make_model, parameter_count


def test_budget_coverage_counts_folds_and_exact_model_sizes():
    grid = ValidationGrid.preset("architecture_benchmark")
    assert grid.size == 1536
    assert grid.seeds == ((11, 101), (22, 202), (33, 303))
    assert len(grid.excluded) == 8
    assert ("superconductivity", "hypergraph_mgs_kan", 64000, 872965) in grid.excluded
    plan = list(grid._series_plan("check", "cuda:1", ResourceSettings()))
    assert len(set(series.key for _, _, series in plan)) == len(plan)
    folds = Counter((series.dataset, series.models[0], series.folds[0]) for _, _, series in plan)
    for dataset, _, _, stage, settings in grid.plan():
        model, = stage.models
        for fold in dataset_class(dataset).available_folds:
            assert (dataset, model, fold) in folds
        count = parameter_count(make_model(model, settings))
        assert abs(count - stage.parameter_budget) <= 0.05 * stage.parameter_budget
    assert sum(series.size for _, _, series in plan) == grid.size


def test_additive_kan_reproduces_affine_and_single_terms_only():
    settings = ModelSettings(features=4, single_kernels=7, init_seed=42)
    additive = make_model("additive_mgs_kan", settings)
    pairwise = make_model("mgs_kan", settings)
    x = torch.randn(12, 4)
    affine, singles, _ = pairwise.contributions(x)
    torch.testing.assert_close(additive(x), affine + singles.sum(1))
    assert parameter_count(additive) == 5 + 3*4*7


def test_appliances_windows_follow_time_and_stop_at_gaps_and_splits():
    dates = np.datetime64("2016-01-01") + np.arange(100) * np.timedelta64(10, "m")
    dates[90:] += np.timedelta64(10, "m")
    x = np.repeat(np.arange(100)[:, None], 26, axis=1)
    y = np.arange(100, dtype=float)
    # Reader and pointwise protocol both accept source rows out of chronological order.
    args = (x[::-1], y[::-1], dates[::-1], 0)
    raw = AppliancesDataset._from_arrays(*args)
    windows = AppliancesWindows._from_arrays(*args)
    assert [len(windows.train), len(windows.val), len(windows.test)] == [65, 10, 5]
    features, targets = raw.test.tensors
    torch.testing.assert_close(windows.test.tensors[0], torch.stack([features[i:i+6] for i in range(5, 10)]))
    torch.testing.assert_close(windows.test_endpoints().tensors[1], targets[10:])
