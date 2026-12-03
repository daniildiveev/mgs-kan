import numpy as np
import pandas as pd
import pytest

from src.experiments.magic_comparison import MODELS, SEEDS, paired_test, select_comparator


@pytest.fixture
def predictions():
    labels = pd.Series([0, 1, 0, 1], index=[2, 8, 11, 40])
    rows = []
    for model in MODELS:
        for i, seed in enumerate(SEEDS):
            p_true = 0.6 + i * 0.08
            if model == "mgs_kan":
                p_true **= 0.98
            for row, y in labels.items():
                rows.append((row, y, model, seed, p_true if y else 1 - p_true))
    return pd.DataFrame(rows, columns=["row_id", "label", "model", "seed", "p_gamma"]), labels


def test_paired_event_losses_before_seed_averaging(predictions):
    frame, labels = predictions
    result = paired_test(frame.sample(frac=1, random_state=5), labels, "mlp", draws=100)
    assert result["confirmed"]
    assert result["upper"] == pytest.approx(0.98)
    assert result["comparator_log_loss"] == pytest.approx(-np.log(0.6 + np.arange(5) * 0.08).mean())

    frame.loc[frame.model == "mgs_kan", "p_gamma"] = frame.loc[frame.model == "mlp", "p_gamma"].to_numpy()
    null = paired_test(frame, labels, "mlp", draws=100)
    assert not null["confirmed"]
    assert null["ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "label", "probability"])
def test_rejects_broken_pairing(predictions, damage):
    frame, labels = predictions
    if damage == "missing":
        frame = frame.iloc[1:]
    elif damage == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif damage == "label":
        frame.loc[0, "label"] = 1 - frame.loc[0, "label"]
    else:
        frame.loc[0, "p_gamma"] = np.inf
    with pytest.raises(ValueError):
        paired_test(frame, labels, "mlp", draws=10)


def test_selects_external_champion_only_on_complete_validation():
    frame = pd.DataFrame([
        (model, seed, score) for model, score in zip(MODELS, [0.4, 0.3, 0.01, 0.01, 0.2, 0.5], strict=True)
        for seed in SEEDS
    ], columns=["model", "seed", "val_log_loss"])
    assert select_comparator(frame) == "ebm"
    with pytest.raises(ValueError, match="complete validation"):
        select_comparator(frame.iloc[:-1])
