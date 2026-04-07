import numpy as np
from torch.utils.data import Dataset


class CliefDataset(Dataset):
    def __init__(self, count: int = 10) -> None:  # noqa: ARG002
        self.count = count
        self.data = np.random.rand(  # noqa: NPY002
            count,
            16000,
        ).astype(np.float32)
        self.labels = np.random.randint(0, 2, size=count)  # noqa: NPY002

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> tuple:
        """Batch x Time"""
        return self.data[idx], self.labels[idx]
