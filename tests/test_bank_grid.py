import numpy as np
import pandas as pd
import pytest

from src.config import MonitorSettings, TrainingSettings
from src.data.bank_grid import BankMarketing
from src.experiments.bank_grid import BankGridStudy
from src.experiments.classification_benchmark import BenchmarkSettings
from src.experiments.magic_comparison import MODELS, SEEDS, compare_losses
from src.monitoring.client import MonitorSession


def test_bank_encoding_uses_only_train_categories_and_statistics():
    x = pd.DataFrame({"age": [1, 3, 5, 7, 9], "job": ["a", "b", "new", "new", "b"]})
    data = BankMarketing.from_rows(x, pd.Series([0, 1, 1, 0, 1]), ([0, 1], [2], [3, 4]))
    assert data.splits.columns == ("numeric__age", "category__job_a", "category__job_b")
    assert data.splits.val.tensors[0].tolist() == [[3, 0, 0]]
    assert data.raw["val"].job.tolist() == ["new"]
    assert data.manifest.row_id.tolist() == [1, 2, 3, 4, 5]


def test_bank_bootstrap_pairs_ordered_calls_in_contiguous_blocks():
    n, block, draws, seed = 12, 4, 160, 41
    labels = pd.Series([0, 1] * 6, index=range(1, n + 1))
    records = []
    for model in MODELS:
        p = np.linspace(.52, .94, n) if model == "mgs_kan" else np.full(n, .8)
        for init in SEEDS:
            records.extend(zip(labels.index, labels, [model] * n, [init] * n, np.where(labels, p, 1 - p)))
    pred = pd.DataFrame(records, columns=["row_id", "label", "model", "seed", "p_positive"])
    result = compare_losses(pred.sample(frac=1, random_state=11), labels, "mlp", block_size=block,
                            comparisons=3, draws=draws, seed=seed)
    rng = np.random.default_rng(seed)
    losses = -np.log(np.linspace(.52, .94, n))
    ratios = []
    for _ in range(draws):
        starts = rng.integers(n - block + 1, size=n // block)
        sampled = np.concatenate([losses[i:i + block] for i in starts])
        ratios.append(sampled.mean() / -np.log(.8))
    assert [result["lower"], result["upper"]] == pytest.approx(np.quantile(ratios, [0.05 / 6, 1 - 0.05 / 6]))


@pytest.mark.parametrize(("exception", "kind", "reason"), [
    (KeyboardInterrupt(), "interrupted", None),
    (OSError(28, "disk full"), "failed", "disk_full"),
])
def test_monitor_terminal_event_on_failed_or_interrupted_study(tmp_path, monkeypatch, exception, kind, reason):
    events = []
    def post(self, event):
        events.append(event)
        return 204

    def stop(*args, **kwargs):
        raise exception

    monkeypatch.setattr(MonitorSession, "_post", post)
    monkeypatch.setattr(BankMarketing, "load", stop)
    monkeypatch.setenv("MGS_KAN_LOG_DIR", str(tmp_path / "logs"))
    study = BankGridStudy(tmp_path, TrainingSettings(device="cpu"), BenchmarkSettings(),
                          MonitorSettings(endpoint="https://monitor.test/events", token="test"))
    with pytest.raises(type(exception)):
        study.run(tmp_path)
    assert events[0].kind == "started" and events[0].total == 60
    assert (events[-1].kind, events[-1].reason) == (kind, reason)
    assert events[-1].series_id == "bank_marketing"


def test_classification_reports_six_fit_milestones_without_rmse():
    session = MonitorSession(MonitorSettings(endpoint="https://monitor.test/events", token="test"),
                             "bank", 60, "cpu", grid_id="bank-grid")
    for n in range(1, 61):
        if n == 31:
            session.begin_series("grid", 30)
        session.record_result(n)
    event = session._snapshot("heartbeat")
    assert event.completed == 60 and event.first_result is None
    assert [(p.percent, p.completed) for p in event.milestones] == [(10*i, 6*i) for i in range(1, 10)]
    assert [p.series_id for p in event.milestones] == ["bank"] * 5 + ["grid"] * 4
