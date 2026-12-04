"""One monitored classification grid with one validation-selected comparator per dataset."""

import json
from pathlib import Path
from time import monotonic

import pandas as pd

from src.data.bank_grid import BankMarketing, ElectricalGridStability
from src.experiments.binary_classification import build_classifier
from src.experiments.classification_benchmark import BinaryBenchmarkRunner
from src.experiments.failures import failure_reason
from src.experiments.magic_comparison import MODELS, NEURAL_MODELS, SEEDS, compare_losses, select_comparator
from src.experiments.run_log import run_log
from src.monitoring.client import MonitorSession


class BankGridStudy:
    profile = "bank-grid-classification-v1"
    tasks = (BankMarketing, ElectricalGridStability)

    def __init__(self, output, training, settings, monitoring, tracking=None):
        self.output = Path(output)
        self.training = training
        self.settings = settings
        self.tracking = tracking
        self.monitoring = monitoring

    def run(self, root, *, download=False):
        started = monotonic()
        total = len(self.tasks) * len(MODELS) * len(SEEDS)
        grid_id = f"{self.profile}-{self.output.name}"
        session = MonitorSession(self.monitoring, grid_id, total, self.training.device,
                                 grid_id=grid_id, started_at=started)
        completed = 0
        try:
            session.update(completed=0)
            session.start()
            if self.tracking:
                import mlflow
                mlflow.set_tracking_uri(self.tracking.tracking_uri)
                mlflow.set_experiment(self.tracking.experiment_name)
            with run_log("grid") as log:
                for task in self.tasks:
                    session.begin_series(task.name, completed)
                    directory = self.output / task.name
                    directory.mkdir()
                    data = task.load(root, download=download)
                    data.manifest.to_csv(directory / "split.csv", index=False)
                    layouts = {name: build_classifier(name, len(data.splits.columns), self.settings.budget, SEEDS[0])[1]
                               for name in NEURAL_MODELS}
                    protocol = dict(dataset=task.name, archive_sha256=task.digest, models=MODELS, seeds=SEEDS,
                                    features=data.splits.columns, neural_layouts=layouts,
                                    settings=self.settings.model_dump(mode="json"),
                                    training=self.training.model_dump(mode="json"), block_size=task.block_size)
                    (directory / "protocol.json").write_text(json.dumps(protocol, indent=2))
                    runner = BinaryBenchmarkRunner(data, directory, self.training, self.settings, self.tracking,
                                                   profile=self.profile, task=task.name)
                    fits = []
                    for model in MODELS:
                        for seed in SEEDS:
                            fit = runner.fit(model, seed)
                            fits.append(fit)
                            pd.DataFrame(fits).to_csv(directory / "validation-runs.csv", index=False)
                            completed += 1
                            session.record_result(completed)
                            msg = f"{completed}/{total}  {task.name}  {model}  seed {seed}  val {fit['val_log_loss']:.5f}"
                            log.info(msg)
                            print(msg, flush=True)
                    self._score(runner, pd.DataFrame(fits), directory, task.block_size)
        except KeyboardInterrupt:
            session.finish("interrupted")
            raise
        except Exception as error:
            session.finish("failed", failure_reason(error))
            raise
        session.finish("finished", elapsed_seconds=int(monotonic() - started))

    @staticmethod
    def _score(runner, fits, directory, block_size):
        champion = select_comparator(fits)
        (directory / "selection.json").write_text(json.dumps({"competitor": champion}))
        predictions, scores = [], []
        for fit in fits.itertuples(index=False):
            rows, metrics = runner.predict_test(fit)
            predictions.append(rows)
            scores.append(metrics)
        pred = pd.concat(predictions, ignore_index=True)
        pred.to_csv(directory / "test-predictions.csv.gz", index=False)
        runs = pd.DataFrame(scores)
        runs.to_csv(directory / "test-runs.csv", index=False)
        summary = runs.groupby("model").agg(log_loss=("test_log_loss", "mean"), sd=("test_log_loss", "std"),
                                            accuracy=("accuracy", "mean"), roc_auc=("roc_auc", "mean"))
        summary.sort_values("log_loss").to_csv(directory / "test-summary.csv")
        labels = runner.test_rows.set_index("row_id").label
        comparisons = []
        for role, name, family_size in (("primary", champion, 3), ("secondary", "additive_mgs_kan", 2),
                                        ("secondary", "mlp", 2)):
            result = compare_losses(pred, labels, name, block_size=block_size, comparisons=family_size)
            comparisons.append(dict(role=role, gain_low_pct=100 * (1 - result["upper"]),
                                    gain_high_pct=100 * (1 - result["lower"]), **result))
        pd.DataFrame(comparisons).to_csv(directory / "comparisons.csv", index=False)
