"""Parameter-matched architectures and validation diagnostics for binary classification."""

from contextlib import nullcontext
from time import monotonic

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data.binary_classification import BinarySplits
from src.experiments.architectures import fit_architecture
from src.models import make_model, parameter_count
from src.training.binary import BinaryTrainer

BUDGETS = {"circles": 1_000, "xor": 4_000, "adult": 64_000}
MODELS = ("mlp", "fastkan", "additive_mgs_kan", "mgs_kan")
SEEDS = ((11, 101), (22, 202), (33, 303))


def build_classifier(name, inputs, budget, seed):
    if name == "fastkan":
        from fastkan import FastKAN

        # Upstream [d, h, 1], eight fixed grid points, SiLU base and two LayerNorms.
        width = max(2, round((budget - 2 * inputs - 1) / (9 * inputs + 12)))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            model = FastKAN([inputs, width, 1], num_grids=8)
        layout = {"hidden_width": width, "grid_points": 8}
    else:
        settings = fit_architecture(name, inputs, budget).model_copy(update={"init_seed": seed})
        model = make_model(name, settings)
        fields = {"mlp": {"mlp_width"}, "mgs_kan": {"single_kernels", "pair_kernels"},
                  "additive_mgs_kan": {"single_kernels"}}
        layout = settings.model_dump(include=fields[name])
    count = parameter_count(model)
    if abs(count - budget) > 0.05 * budget:
        raise ValueError(f"{name} with {inputs} inputs has {count} parameters for budget {budget}")
    return model, {"parameters": count, **layout}


@torch.inference_mode()
def xor_ranking(model, data: BinarySplits, batch_size: int):
    """Increase in validation BCE upon removing exactly one pair contribution."""
    model.eval()
    device = next(model.parameters()).device
    changes = torch.zeros(len(model.pairs), device=device)
    for x, y in DataLoader(data.val, batch_size=batch_size):
        affine, singles, pairs = model.contributions(x.to(device))
        logits = affine + singles.sum(1) + pairs.sum(1)
        y = y.to(device)
        base = F.binary_cross_entropy_with_logits(logits, y, reduction="sum")
        removed = logits[:, None] - pairs
        losses = F.binary_cross_entropy_with_logits(removed, y[:, None].expand_as(removed), reduction="none")
        changes += losses.sum(0) - base
    frame = pd.DataFrame(model.pairs.cpu().tolist(), columns=["i", "j"])
    frame["delta_val_log_loss"] = (changes / len(data.val)).cpu().numpy()
    frame["true_pair"] = [(i, j) == data.hidden_pair for i, j in zip(frame.i, frame.j)]
    frame["rank"] = frame.delta_val_log_loss.rank(ascending=False, method="max").astype(int)
    return frame.sort_values(["rank", "i", "j"])


class ClassificationRunner:
    """Execute one matched trial and persist the validation-selected model."""

    def __init__(self, output, training, *, tracking=None):
        self.output = output
        self.training = training
        self.tracking = tracking

    def run_trial(self, task, data, name, init_seed, shuffle_seed):
        budget = BUDGETS[task]
        model, layout = build_classifier(name, len(data.columns), budget, init_seed)
        settings = self.training.model_copy(update={"seed": shuffle_seed})
        trainer = BinaryTrainer(model, settings)
        trial = f"{task}-{name}-{init_seed}-{shuffle_seed}"
        directory = self.output / trial
        directory.mkdir()
        filename = "best.pt"
        context = nullcontext(None)
        if self.tracking is not None:
            import mlflow

            context = mlflow.start_run(run_name=trial, tags={"profile": "binary-classification-v1"})
            filename = self.tracking.checkpoint_file

        params = dict(task=task, model=name, budget=budget, init_seed=init_seed, shuffle_seed=shuffle_seed,
                      n_features=len(data.columns), train_rows=len(data.train), val_rows=len(data.val),
                      test_rows=len(data.test), epochs=settings.epochs, batch_size=settings.batch_size,
                      device=str(trainer.device), learning_rate=settings.learning_rate, optimizer="Adam", **layout)
        with context as run:
            if run is not None:
                mlflow.log_params(params)
            start = monotonic()
            checkpoint, history = trainer.fit(data, mlflow.log_metrics if run is not None else None)
            elapsed = monotonic() - start
            checkpoint.save(directory / filename)
            best = min(history, key=lambda row: row["val_log_loss"])
            metrics = {**trainer.evaluate(data.test, auc=task == "adult"), "best_epoch": best["epoch"],
                       "best_val_log_loss": best["val_log_loss"], "training_seconds": elapsed}
            if task == "xor" and name == "mgs_kan":
                ranking = xor_ranking(trainer.model, data, settings.batch_size)
                ranking.to_csv(directory / "xor-pairs.csv", index=False)
                metrics["true_pair_rank"] = int(ranking.loc[ranking.true_pair, "rank"].item())
            record = {**params, **metrics, "run_id": run.info.run_id if run else None,
                      "checkpoint": str(directory / filename)}
            pd.DataFrame(history).to_csv(directory / "epochs.csv", index=False)
            pd.DataFrame([record]).to_csv(directory / "result.csv", index=False)
            if run is not None:
                mlflow.log_metrics(metrics, step=best["epoch"])
                mlflow.log_artifacts(str(directory))
        return record
