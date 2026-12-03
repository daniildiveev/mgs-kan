"""Single-logit classifiers, with validation-selected checkpoints."""

from collections.abc import Callable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.config import TrainingSettings
from src.data.binary_classification import BinarySplits
from src.training.checkpoint import Checkpoint
from src.training.trainer import _resolve_device


class BinaryTrainer:
    def __init__(self, model: torch.nn.Module, settings: TrainingSettings):
        self.settings = settings
        self.device = _resolve_device(settings.device)
        self.model = model.to(self.device)

    def _logits(self, features):
        return self.model(features.to(self.device)).reshape(len(features))

    @torch.inference_mode()
    def logits(self, partition: TensorDataset) -> torch.Tensor:
        self.model.eval()
        batches = DataLoader(partition, batch_size=self.settings.batch_size)
        return torch.cat([self._logits(batch[0]).cpu() for batch in batches])

    def fit(self, data: BinarySplits, log_epoch: Callable | None = None):
        settings = self.settings
        batches = DataLoader(data.train, batch_size=settings.batch_size, shuffle=True,
                             generator=torch.Generator().manual_seed(settings.seed))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=settings.learning_rate)
        best_loss = float("inf")
        history = []
        for epoch in range(1, settings.epochs + 1):
            self.model.train()
            total = torch.zeros((), device=self.device)
            for x, y in batches:
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(self._logits(x), y.to(self.device))
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(y)
            train_loss = total.item() / len(data.train)
            val_loss = F.binary_cross_entropy_with_logits(self.logits(data.val), data.val.tensors[1]).item()
            if not np.isfinite([train_loss, val_loss]).all():
                raise ValueError("Nonfinite binary cross-entropy")
            metrics = {"train_log_loss": train_loss, "val_log_loss": val_loss}
            history.append({"epoch": epoch, **metrics})
            if log_epoch is not None:
                log_epoch(metrics, step=epoch)
            if val_loss < best_loss:
                checkpoint = Checkpoint.capture(self.model, optimizer, epoch)
                best_loss = val_loss
        checkpoint.restore(self.model)
        return checkpoint, history

    def evaluate(self, partition: TensorDataset, *, auc: bool):
        y = partition.tensors[1]
        logits = self.logits(partition)
        metrics = {
            "test_log_loss": F.binary_cross_entropy_with_logits(logits, y).item(),
            "test_accuracy": ((logits >= 0) == y.bool()).float().mean().item(),
        }
        if auc:
            metrics["test_roc_auc"] = float(roc_auc_score(y.numpy(), logits.numpy()))
        return metrics
