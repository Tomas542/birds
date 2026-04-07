import hydra
import pytorch_lightning as pl
import torch
import torchmetrics
from omegaconf import DictConfig
from torch import optim


class CliefClassifierModule(pl.LightningModule):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        # TODO: split metrics into train/val/test and put them into shared_step
        self.train_metrics = torchmetrics.MetricCollection(
            {
                "Accuracy": torchmetrics.Accuracy("multiclass", num_classes=self.cfg.num_classes),
                "Precision": torchmetrics.Precision("multiclass", num_classes=self.cfg.num_classes),
                "Recall": torchmetrics.Recall("multiclass", num_classes=self.cfg.num_classes),
                "F1": torchmetrics.F1Score("multiclass", num_classes=self.cfg.num_classes),
            },
            prefix="train_",
        )
        self.cfg = cfg
        self.clief_model = hydra.utils.instantiate(self.cfg.model)
        self.criterion = hydra.utils.instantiate(self.cfg.criterion)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.clief_model(features)

    def __shared_step(self, batch: tuple) -> tuple[torch.Tensor]:
        features, labels = batch
        preds = self(features)
        return preds, labels

    def train_step(self, batch: tuple, _: int = 0) -> None:
        preds, labels = self.__shared_step(batch)
        self.train_metrics(preds, labels)
        return self.criterion(preds, labels)

    def validation_step(self, batch: tuple, _: int = 0) -> None:
        preds, labels = self.__shared_step(batch)

    def test_step(self, batch: tuple, _: int = 0) -> None:
        preds, labels = self.__shared_step(batch)

    def configure_optimizer(self) -> optim.AdamW:
        return optim.AdamW(self.clief_model.parameters(), lr=self.cfg.optimizer.lr)
