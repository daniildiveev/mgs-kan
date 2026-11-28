"""Held-out evaluation and paired, fold-balanced architecture comparisons."""

import json
from dataclasses import replace
from math import isclose

import pandas as pd

from src.data import dataset_class, load_dataset
from src.experiments.architectures import TEMPORAL_DATASETS
from src.models import make_model, parameter_count
from src.paths import DATA_DIR
from src.training import Trainer


def evaluate_checkpoints(grid, runs, tracker, *, root=DATA_DIR):
    candidates = {(name, stage.name): (stage, settings) for name, _, _, stage, settings in grid.plan()}
    expected = {(name, stage, fold, init, shuffle) for name, stage in candidates
                for fold in dataset_class(name).available_folds for init, shuffle in grid.seeds}
    keys = ["dataset", "stage", "fold", "init_seed", "shuffle_seed"]
    observed = set(runs[keys].itertuples(index=False, name=None))
    if observed != expected or runs.run_id.nunique() != len(expected) or len(runs) != len(expected):
        raise ValueError("Expected one distinct validation checkpoint per planned trial")

    scores = []
    for (name, fold), group in runs.groupby(["dataset", "fold"], sort=False):
        data = load_dataset(name, fold=int(fold), root=root)
        target = name.removesuffix("_window6")
        test = data.test
        if name in TEMPORAL_DATASETS:
            windows = load_dataset(f"{name}_window6", fold=int(fold), root=root)
            if windows.source_sha256 != data.source_sha256:
                raise ValueError(f"Dataset changed during evaluation: {name}")
            test = windows.test_endpoints()
        heldout = replace(data, test=test)
        variance = data.inverse_target(test.tensors[1].double()).var(correction=0).item()
        for row in group.itertuples(index=False):
            stage, settings = candidates[name, row.stage]
            opts = settings.model_copy(update={"init_seed": row.init_seed})
            model = make_model(row.model, opts)
            logged = tracker.client.get_run(row.run_id).data
            params = logged.params
            if (row.model not in stage.models or parameter_count(model) != row.parameters
                    or params.get("dataset_sha256") != data.source_sha256
                    or params.get("target_column") != data.target_column
                    or params.get("input_protocol") != data.input_protocol
                    or json.loads(params["feature_columns"]) != list(data.columns)):
                raise ValueError(f"Incompatible checkpoint {row.run_id}")
            trainer = Trainer(model, tracker=tracker)
            if trainer.load_checkpoint(run_id=row.run_id) != row.best_epoch:
                raise ValueError(f"Checkpoint epoch mismatch for {row.run_id}")
            validation = trainer.evaluate(replace(data, test=data.val))
            if not isclose(validation, row.val_rmse, rel_tol=1e-4, abs_tol=1e-4):
                raise ValueError(f"Validation RMSE mismatch for {row.run_id}")
            rmse = trainer.evaluate(heldout)
            last_val = logged.metrics.get("val_rmse", float("nan"))
            scores.append(dict(row._asdict(), task=target, budget=stage.parameter_budget,
                               last_val_rmse=last_val, last_minus_best_val_rmse=last_val-row.val_rmse,
                               n_test=len(test), test_rmse=rmse,
                               test_r2=1-rmse**2/variance if variance > 0 else float("nan")))
    return pd.DataFrame(scores)


def benchmark_tables(scores):
    keys = ["task", "budget", "fold", "init_seed", "shuffle_seed"]
    base = scores.loc[scores.model == "mlp", keys + ["n_test", "test_rmse"]].rename(
        columns={"n_test": "baseline_n", "test_rmse": "mlp_rmse"})
    paired = scores.merge(base, on=keys, how="left", validate="many_to_one")
    if not paired.n_test.eq(paired.baseline_n).all():
        raise ValueError("Every score needs a paired MLP on the same test rows")
    paired["delta_vs_mlp"] = paired.test_rmse - paired.mlp_rmse
    paired["delta_pct_vs_mlp"] = 100 * paired.delta_vs_mlp / paired.mlp_rmse.replace(0, float("nan"))
    metrics = ["test_rmse", "test_r2", "delta_vs_mlp", "delta_pct_vs_mlp",
               "parameters", "seconds", "best_epoch", "last_minus_best_val_rmse"]
    group = ["task", "budget", "model"]
    folds = paired.groupby([*group, "fold"], as_index=False)[metrics].mean()
    summary = folds.groupby(group)[metrics].mean().join(folds.groupby(group).size().rename("n_folds"))
    return paired, folds, summary.reset_index()
