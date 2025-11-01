"""Calibrate conformal prediction thresholds for trained models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
import yaml

from src.data.datamodule import SipakmedDataModule
from src.evaluation.conformal import calibrate_mondrian
from src.training.lit_module import PapSmearLitModule
from src.utils.seed import seed_everything


def _to_dict(config_section: Any) -> Dict[str, Any]:
    return OmegaConf.to_container(config_section, resolve=True) if isinstance(config_section, DictConfig) else config_section


def _load_module_from_checkpoint(
    checkpoint_path: Path,
    model_cfg: Dict[str, Any],
    training_cfg: Dict[str, Any],
    class_names,
    class_weights,
) -> PapSmearLitModule:
    module = PapSmearLitModule(
        model_cfg=model_cfg,
        training_cfg=training_cfg,
        class_names=class_names,
        class_weights=class_weights,
    )

    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if "state_dict" in state_dict:
        module.load_state_dict(state_dict["state_dict"])
    else:
        module.load_state_dict(state_dict)

    module.eval()
    return module


def _collect_probabilities(module: PapSmearLitModule, dataloader, device: torch.device):
    probs_list = []
    labels_list = []

    module.to(device)
    with torch.no_grad():
        for batch in dataloader:
            images, labels = batch[:2]
            images = images.to(device)
            logits = module(images)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(probs)
            labels_list.append(labels.numpy())

    probabilities = np.concatenate(probs_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    return probabilities, labels


@hydra.main(config_path="../src/config", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))

    checkpoint_path = Path(cfg.get("checkpoint_path", "")).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError("checkpoint_path must point to a trained model checkpoint.")

    conformal_cfg = cfg.get("conformal", {})
    alpha = float(conformal_cfg.get("alpha", 0.1))
    split = conformal_cfg.get("split", "validation")

    dataset_cfg = _to_dict(cfg.data.dataset)
    dataloader_cfg = _to_dict(cfg.data.dataloader)
    model_cfg = _to_dict(cfg.model)
    training_cfg = _to_dict(cfg.training)

    datamodule = SipakmedDataModule(dataset_cfg, dataloader_cfg)
    datamodule.setup(stage="fit")
    datamodule.setup(stage="test")

    if split == "validation":
        dataloader = datamodule.val_dataloader()
    elif split == "test":
        dataloader = datamodule.test_dataloader()
    else:
        raise ValueError("conformal.split must be either 'validation' or 'test'")

    if dataloader is None:
        raise RuntimeError(f"Requested split '{split}' is not available. Ensure val/test split exists.")

    module = _load_module_from_checkpoint(
        checkpoint_path,
        model_cfg=model_cfg,
        training_cfg=training_cfg,
        class_names=datamodule.get_class_names(),
        class_weights=datamodule.get_class_weights(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probabilities, labels = _collect_probabilities(module, dataloader, device)

    conformal_result = calibrate_mondrian(
        probabilities=probabilities,
        labels=labels,
        class_names=datamodule.get_class_names(),
        alpha=alpha,
    )

    output_path = cfg.get("conformal", {}).get("output_path")
    if output_path is None:
        output_path = Path(cfg.output_dir) / cfg.experiment_tag / "conformal_thresholds.yaml"
    else:
        output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "alpha": conformal_result.alpha,
        "thresholds": conformal_result.thresholds,
        "coverage": conformal_result.coverage,
        "split": split,
        "checkpoint": str(checkpoint_path),
    }

    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=True)

    print(f"Saved conformal thresholds to {output_path}")
    print(f"Empirical coverage: {conformal_result.coverage:.4f}")


if __name__ == "__main__":
    main()

