"""Train a baseline classifier on SIPaKMeD using Hydra + PyTorch Lightning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl

from src.data.datamodule import SipakmedDataModule
from src.training.callbacks import build_callbacks
from src.training.lit_module import PapSmearLitModule
from src.utils.seed import seed_everything


def _configure_loggers(cfg: DictConfig, output_dir: Path) -> List[pl.loggers.Logger]:
    loggers: List[pl.loggers.Logger] = []
    logger_cfg = cfg.training.get("logger", {})

    tb_cfg = logger_cfg.get("tensorboard", {})
    if tb_cfg.get("enabled", True):
        save_dir = Path(tb_cfg.get("save_dir", output_dir / "tensorboard"))
        save_dir.mkdir(parents=True, exist_ok=True)
        loggers.append(pl.loggers.TensorBoardLogger(save_dir=str(save_dir), name=""))

    wandb_cfg = logger_cfg.get("wandb", {})
    if wandb_cfg.get("enabled", False):
        from pytorch_lightning.loggers import WandbLogger

        wandb_logger = WandbLogger(
            project=wandb_cfg.get("project", cfg.project_name),
            name=cfg.experiment_tag,
            entity=wandb_cfg.get("entity"),
            mode="offline" if wandb_cfg.get("offline", False) else "online",
        )
        loggers.append(wandb_logger)

    return loggers


def _to_dict(config_section: Any) -> Dict[str, Any]:
    return OmegaConf.to_container(config_section, resolve=True) if isinstance(config_section, DictConfig) else config_section


@hydra.main(version_base="1.3", config_path="../src/config", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_cfg = _to_dict(cfg.data.dataset)
    dataloader_cfg = _to_dict(cfg.data.dataloader)
    model_cfg = _to_dict(cfg.model)
    training_cfg = _to_dict(cfg.training)

    datamodule = SipakmedDataModule(dataset_cfg, dataloader_cfg)
    datamodule.setup(stage="fit")

    lit_module = PapSmearLitModule(
        model_cfg=model_cfg,
        training_cfg=training_cfg,
        class_names=datamodule.get_class_names(),
        class_weights=datamodule.get_class_weights(),
    )

    callbacks = build_callbacks(training_cfg, output_dir)
    loggers = _configure_loggers(cfg, output_dir)

    trainer_cfg = _to_dict(cfg.training.get("trainer"))
    trainer = pl.Trainer(callbacks=callbacks, logger=loggers, **trainer_cfg)

    trainer.fit(lit_module, datamodule=datamodule)


if __name__ == "__main__":
    main()

