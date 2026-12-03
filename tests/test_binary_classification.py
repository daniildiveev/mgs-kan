from itertools import combinations

import pytest
import torch

pytest.importorskip("sklearn")

from src.config import TrainingSettings
from src.data.binary_classification import synthetic_task
from src.experiments.binary_classification import BUDGETS, MODELS, build_classifier, xor_ranking
from src.training.binary import BinaryTrainer


@pytest.mark.parametrize(("task", "inputs"), [("circles", 2), ("xor", 12), ("adult", 108)])
@pytest.mark.parametrize("name", MODELS)
def test_binary_classifier_budget(task, inputs, name):
    if name == "fastkan":
        pytest.importorskip("fastkan")
    model, layout = build_classifier(name, inputs, BUDGETS[task], 11)
    assert abs(layout["parameters"] / BUDGETS[task] - 1) <= 0.05
    assert model(torch.zeros(3, inputs)).numel() == 3


def test_xor_validation_ablation_matches_single_pair():
    data = synthetic_task("xor", 11)
    model, _ = build_classifier("mgs_kan", len(data.columns), BUDGETS["xor"], 11)
    ranking = xor_ranking(model, data, 64)
    assert set(zip(ranking.i, ranking.j)) == set(combinations(range(12), 2))
    match, = ranking.loc[ranking.true_pair].itertuples()
    assert (match.i, match.j) == data.hidden_pair
    x, y = data.val.tensors
    with torch.no_grad():
        loss = torch.nn.BCEWithLogitsLoss()
        base = loss(model(x), y)
        index = (model.pairs == torch.tensor(data.hidden_pair)).all(dim=1).nonzero().item()
        model.pair_amplitude[index].zero_()
        expected = (loss(model(x), y) - base).item()
    assert match.delta_val_log_loss == pytest.approx(expected, abs=1e-6)


def test_classifier_restores_best_validation_epoch():
    data = synthetic_task("circles", 11)
    model, _ = build_classifier("mlp", 2, BUDGETS["circles"], 11)
    trainer = BinaryTrainer(model, TrainingSettings(epochs=3, device="cpu", batch_size=256))
    checkpoint, history = trainer.fit(data)
    expected = min(history, key=lambda row: row["val_log_loss"])
    assert checkpoint.restore(model) == expected["epoch"]
    assert trainer.evaluate(data.val, auc=False)["test_log_loss"] == pytest.approx(expected["val_log_loss"])
