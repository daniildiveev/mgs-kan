"""Predeclared comparator and paired event-level inference for MAGIC."""

import numpy as np
import pandas as pd

from src.experiments.binary_classification import MODELS as NEURAL_MODELS

MODELS = (*NEURAL_MODELS, "ebm", "catboost")
SEEDS = (11, 22, 33, 44, 55)
SHUFFLE_SEEDS = dict(zip(SEEDS, (101, 202, 303, 404, 505), strict=True))
EXTERNAL = ("mlp", "fastkan", "ebm", "catboost")


def event_loss(y, probability):
    probability = np.asarray(probability, dtype=np.float64)
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Expected finite class probabilities in [0, 1]")
    p = probability.clip(1e-15, 1 - 1e-15)
    return np.where(np.asarray(y) == 1, -np.log(p), -np.log1p(-p))


def select_comparator(validation):
    wide = validation.pivot(index="seed", columns="model", values="val_log_loss")
    if (set(wide.index) != set(SEEDS) or set(wide.columns) != set(MODELS)
            or not np.isfinite(wide.to_numpy()).all()):
        raise ValueError("Expected complete validation losses for six models and five seeds")
    return str(wide.loc[:, list(EXTERNAL)].mean().idxmin())


def paired_test(predictions, expected_labels, competitor, *, draws=10000, seed=8675309):
    """Average losses across seeds first; resample the same test events on both sides."""
    if competitor not in EXTERNAL:
        raise ValueError("Expected an external comparator selected on validation")
    frame = predictions.copy()
    labels = frame.row_id.map(expected_labels)
    if (expected_labels.index.has_duplicates or set(frame.row_id) != set(expected_labels.index)
            or not expected_labels.isin([0, 1]).all() or not labels.eq(frame.label).all()):
        raise ValueError("Test row IDs or labels differ from the split manifest")
    frame["loss"] = event_loss(frame.label, frame.p_gamma)
    wide = frame.pivot(index="row_id", columns=["model", "seed"], values="loss").sort_index()
    expected = pd.MultiIndex.from_product([MODELS, SEEDS], names=["model", "seed"])
    if set(wide.columns) != set(expected) or wide.isna().any().any():
        raise ValueError("Incomplete test model / seed / row grid")

    target = wide["mgs_kan"].mean(axis=1).to_numpy()
    reference = wide[competitor].mean(axis=1).to_numpy()
    ratio = target.mean() / reference.mean()
    rng = np.random.default_rng(seed)
    ratios = np.empty(draws)
    for start in range(0, draws, 64):
        batch = ratios[start:start + 64]
        ids = rng.integers(len(wide), size=(len(batch), len(wide)))
        batch[:] = target[ids].mean(axis=1) / reference[ids].mean(axis=1)

    tail = 0.05 / (2 * 3)  # Two-sided, Bonferroni for the three proposed datasets.
    low, high = np.quantile(ratios, [tail, 1 - tail])
    return dict(competitor=competitor, test_rows=len(wide), repeats=len(SEEDS),
                mgs_log_loss=target.mean(), comparator_log_loss=reference.mean(),
                ratio=ratio, relative_gain_pct=100 * (1 - ratio), lower=low, upper=high,
                bootstrap_draws=draws, bootstrap_seed=seed, confidence=1 - 2 * tail,
                threshold_ratio=0.99, confirmed=bool(high < 0.99))
