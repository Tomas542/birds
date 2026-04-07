import logging

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf

from data import SpoofDataModule
from model import CliefClassifierModule
from utils import get_callbacks

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path="./configs", config_name="main.yaml")
def main(cfg: DictConfig) -> None:
    if cfg.get("seed"):
        pl.seed_everything(cfg.seed)
    logger = hydra.utils.instantiate(cfg.logger)
    callbacks = get_callbacks(cfg.callbacks)
    print(OmegaConf.to_yaml(cfg, resolve=True))  # if log.info it will save to hydra

    lm = CliefClassifierModule(cfg.lightning_module)
    dm: SpoofDataModule = hydra.utils.instantiate(cfg.datamodule)
    trainer: pl.Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger, callbacks=callbacks)

    trainer.fit(model=lm, datamodule=lm)
    trainer.test(model=lm, datamodule=dm)


if __name__ == "__main__":
    main()
