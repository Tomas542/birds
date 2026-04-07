from enum import Enum

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from .dataset import CliefDataset


class TaskType(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class BirdCliefDataModule(pl.LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        num_workers: int,
        pin_memory: bool,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory if torch.cuda.is_available() else False

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def setup(self, stage: str) -> None:
        match stage:
            case "fit":
                pass
            case "test":
                pass
        raise NotImplementedError("No stages supported")

    def __get_dataloader(self, dataset: CliefDataset, task_type: TaskType) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            pin_memory=self.pin_memory,
            num_workers=self.num_workers,
            shuffle=task_type == TaskType.TRAIN,
            drop_last=task_type == TaskType.TRAIN,
        )

    def train_dataloader(self) -> DataLoader:
        return self.__get_dataloader(self.train_dataset, TaskType.TRAIN)

    def val_dataloader(self) -> DataLoader:
        return self.__get_dataloader(self.val_dataset, TaskType.VAL)

    def test_dataloader(self) -> DataLoader:
        return self.__get_dataloader(self.test_dataset, TaskType.TEST)
