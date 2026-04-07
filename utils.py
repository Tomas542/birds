import hydra
from omegaconf import DictConfig
from pytorch_lightning.callbacks import Callback
from torch_audiomentations import Compose


def get_callbacks(cfg: DictConfig) -> list[Callback]:
    callbacks = []
    for callback_name in cfg:
        if callback_name != "default":
            callbacks.append(hydra.utils.instantiate(cfg[callback_name]))
    return callbacks


def get_audiomentations(cfg: DictConfig) -> Compose:
    augmentations = []
    for augmentation_name in cfg:
        if augmentation_name != "default":
            augmentations.append(hydra.utils.instantiate(cfg[augmentation_name]))
    return Compose(augmentations)
