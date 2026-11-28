"""One resumable grid with all supported folds, budgets and evaluation protocols."""

from functools import lru_cache
from itertools import groupby

import pandas as pd

from src.config import ResourceSettings
from src.data import dataset_class, load_dataset
from src.experiments.architectures import (
    BUDGETS, POINT_MODELS, TEMPORAL_DATASETS, WINDOW_MODELS, count_parameters, fit_architecture,
)
from src.experiments.benchmark_results import benchmark_tables
from src.experiments.search import BENCHMARKS, SearchStage, ValidationGrid, parameter_budget_stages
from src.paths import DATA_DIR
from src.tracking import MlflowTracker


class ArchitectureBenchmark(ValidationGrid):
    excluded: tuple[tuple[str, str, int, int], ...] = ()

    @classmethod
    def build(cls, datasets=None):
        selected = BENCHMARKS if datasets is None else datasets
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(BENCHMARKS):
            raise ValueError(f"Choose distinct benchmark datasets from {BENCHMARKS}")
        readers = (*selected, *(f"{name}_window6" for name in selected if name in TEMPORAL_DATASETS))
        # Preserve the exact settings of the previous Airfoil/Power Plant study where possible.
        legacy = {(dataset, stage.parameter_budget, model): settings
                  for stage in parameter_budget_stages() for dataset, settings in stage.dataset_settings.items()
                  for model in stage.models}
        stages, excluded = [], []
        for budget in BUDGETS:
            for model in (*POINT_MODELS, *WINDOW_MODELS):
                candidates = {}
                for dataset in readers:
                    if dataset.endswith("_window6") != (model in WINDOW_MODELS):
                        continue
                    inputs = len(dataset_class(dataset).columns)
                    settings = legacy.get((dataset, budget, model))
                    if settings is None:
                        settings = fit_architecture(model, inputs, budget)
                    settings = settings.model_copy(update={"features": inputs})
                    count = count_parameters(model, settings)
                    if abs(count - budget) > budget * 0.05:
                        excluded.append((dataset, model, budget, count))
                    else:
                        candidates[dataset] = settings
                if candidates:
                    stages.append(SearchStage(name=f"{model}-{budget}", models=(model,), parameter_budget=budget,
                                              settings=next(iter(candidates.values())), dataset_settings=candidates))
        return cls(datasets=readers, stages=tuple(stages), reuse_matching_validation=True, excluded=tuple(excluded))

    def plan(self):
        for dataset in self.datasets:
            for stage in self.stages:
                if dataset in stage.dataset_settings:
                    yield dataset, "all", None, stage, stage.dataset_settings[dataset]

    @property
    def size(self):
        return sum(len(dataset_class(dataset).available_folds) * len(self.seeds)
                   for dataset, _, _, _, _ in self.plan())

    def _series_plan(self, version, device, resources):
        # MatchingTrials represents a single fold. Keep a distinct resumable series per fold.
        series_plan = []
        for label, stage, series in super()._series_plan(version, device, resources):
            for fold in dataset_class(series.dataset).available_folds:
                series_plan.append((label, stage, series.model_copy(update={
                    "folds": (fold,), "series_id": f"{series.series_id}-fold-{fold}",
                })))
        yield from sorted(series_plan, key=lambda entry: (entry[2].dataset, entry[2].folds))

    @staticmethod
    def _matching_history(plan, tracker, root, download):
        matches = {}
        for (name, folds), entries in groupby(plan, key=lambda entry: (entry[2].dataset, entry[2].folds)):
            data = load_dataset(name, fold=folds[0], root=root, download=download)
            for _, _, series in entries:
                matches[series.key] = tracker.matching_validation_trials(series, data)
        return matches

    def preview(self, *, version, device, tracking, root=DATA_DIR, download=False):
        plan = list(self._series_plan(version, device, ResourceSettings()))
        matches = self._matching_history(plan, MlflowTracker(tracking), root, download)
        budgets = {stage.name: stage.parameter_budget for stage in self.stages}
        count = lru_cache(maxsize=None)(count_parameters)
        rows = []
        for _, stage, series in plan:
            model, = series.models
            cached = len(matches[series.key].completed)
            rows.append(dict(dataset=series.dataset, fold=series.folds[0], model=model, budget=budgets[stage],
                             parameters=count(model, series.model_settings), planned=series.size,
                             cached=cached, new=series.size - cached))
        return pd.DataFrame(rows)

    def compare(self, rows):
        """Summarize held-out scores with equal weight per outer fold."""
        return benchmark_tables(rows)[2]
