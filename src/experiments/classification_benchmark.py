"""Fit and reload the six classifiers used in the UCI confirmation study."""

from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from pydantic import PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict
from sklearn.metrics import roc_auc_score

from src.data.bank_grid import ClassificationDataset
from src.data.magic import MagicDataset
from src.experiments.binary_classification import build_classifier
from src.experiments.magic_comparison import NEURAL_MODELS, SHUFFLE_SEEDS, event_loss
from src.training.binary import BinaryTrainer
from src.training.checkpoint import Checkpoint


class BenchmarkSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CLASSIFICATION_", frozen=True)
    budget: PositiveInt = 16000
    cpu_threads: PositiveInt = 2
    ebm_rounds: PositiveInt = 5000
    ebm_bags: PositiveInt = 8
    cat_iterations: PositiveInt = 1500


class BinaryBenchmarkRunner:
    def __init__(self, dataset: MagicDataset | ClassificationDataset, output: Path, training, settings: BenchmarkSettings,
                 tracking=None, *, profile: str, task: str, probability_column: str = "p_positive"):
        self.profile = profile
        self.task = task
        self.probability_column = probability_column
        self.raw = dataset.raw if isinstance(dataset, ClassificationDataset) else None
        self.data = dataset.splits
        self.test_rows = dataset.manifest.loc[dataset.manifest.split == "test", ["row_id", "label"]]
        self.output = output
        self.training = training
        self.settings = settings
        self.tracking = tracking

    def _neural(self, name, seed):
        model, layout = build_classifier(name, len(self.data.columns), self.settings.budget, seed)
        training = self.training.model_copy(update={"seed": SHUFFLE_SEEDS[seed]})
        return BinaryTrainer(model, training), layout

    def _tree(self, name, seed):
        if name == "ebm":
            from interpret.glassbox import ExplainableBoostingClassifier

            return ExplainableBoostingClassifier(interactions=10, outer_bags=self.settings.ebm_bags,
                                                  max_rounds=self.settings.ebm_rounds,
                                                  n_jobs=self.settings.cpu_threads, random_state=seed)
        if name == "catboost":
            from catboost import CatBoostClassifier

            return CatBoostClassifier(iterations=self.settings.cat_iterations, depth=6, learning_rate=0.05,
                                      random_seed=seed, thread_count=self.settings.cpu_threads, task_type="CPU",
                                      loss_function="Logloss", verbose=False, allow_writing_files=False)
        raise ValueError(f"Unknown benchmark model: {name}")

    def _tree_features(self, name, split):
        if name == "catboost" and self.raw is not None:
            return self.raw[split]
        return getattr(self.data, split).tensors[0].numpy()

    def fit(self, name, seed):
        directory = self.output / f"{name}-{seed}"
        directory.mkdir()
        t = self.data
        y_val = t.val.tensors[1].numpy()
        ctx = nullcontext(None)
        if self.tracking:
            import mlflow
            ctx = mlflow.start_run(run_name=directory.name, tags={"profile": self.profile, "dataset": self.task})
        with ctx as run:
            start = monotonic()
            if name in NEURAL_MODELS:
                trainer, params = self._neural(name, seed)
                checkpoint, history = trainer.fit(t, mlflow.log_metrics if run else None)
                filename = self.tracking.checkpoint_file if run else "best.pt"
                checkpoint.save(directory / filename)
                pd.DataFrame(history).to_csv(directory / "epochs.csv", index=False)
                probabilities = trainer.logits(t.val).double().sigmoid().numpy()
                params.update(budget=self.settings.budget, **trainer.settings.model_dump())
                params["shuffle_seed"] = params.pop("seed")
            else:
                model = self._tree(name, seed)
                x = self._tree_features(name, "train")
                y = t.train.tensors[1].numpy()
                x_val = self._tree_features(name, "val")
                kwargs = {}
                if name == "catboost":
                    kwargs = dict(eval_set=(x_val, y_val), use_best_model=True,
                                  early_stopping_rounds=100)
                    if self.raw is not None:
                        kwargs["cat_features"] = x.select_dtypes(exclude="number").columns.tolist()
                model.fit(x, y.astype(int), **kwargs)
                filename = "classifier.joblib"
                joblib.dump(model, directory / filename)
                probabilities = model.predict_proba(x_val)[:, 1]
                params = model.get_params()
            elapsed = monotonic() - start
            loss = event_loss(y_val, probabilities).mean()
            record = dict(model=name, seed=seed, val_log_loss=loss, fit_seconds=elapsed, filename=filename,
                          run_id=run.info.run_id if run else "")
            if run:
                mlflow.log_params(dict(params, model=name, init_seed=seed))
                mlflow.log_metrics({"selection_val_log_loss": loss, "fit_seconds": elapsed})
                mlflow.log_artifacts(str(directory))
            return record

    def predict_test(self, fit):
        path = self.output / f"{fit.model}-{fit.seed}" / fit.filename
        if fit.model in NEURAL_MODELS:
            trainer, _ = self._neural(fit.model, fit.seed)
            Checkpoint(path.read_bytes()).restore(trainer.model)
            p = trainer.logits(self.data.test).double().sigmoid().numpy()
        else:
            p = joblib.load(path).predict_proba(self._tree_features(fit.model, "test"))[:, 1]
        rows = self.test_rows.assign(model=fit.model, seed=fit.seed, **{self.probability_column: p})
        metrics = dict(test_log_loss=event_loss(rows.label, p).mean(), accuracy=np.mean((p >= .5) == rows.label),
                       roc_auc=roc_auc_score(rows.label, p))
        if self.tracking:
            from mlflow import MlflowClient
            client = MlflowClient(tracking_uri=self.tracking.tracking_uri)
            for key, value in metrics.items():
                client.log_metric(fit.run_id, key, value)
        return rows, dict(model=fit.model, seed=fit.seed, **metrics)
