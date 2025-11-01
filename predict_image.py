"""Run inference on a single Pap smear cell image with optional conformal sets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
import yaml

from src.data.transforms import build_transforms
from src.models.handcrafted import extract_features_from_path
from src.training.lit_module import PapSmearLitModule
from src.utils.seed import seed_everything
from src.evaluation.conformal import predict_with_conformal


def _to_dict(config_section: Any) -> Dict[str, Any]:
    return OmegaConf.to_container(config_section, resolve=True) if isinstance(config_section, DictConfig) else config_section


def _load_module(checkpoint_path: Path, model_cfg: Dict[str, Any], training_cfg: Dict[str, Any], class_names) -> PapSmearLitModule:
    module = PapSmearLitModule(
        model_cfg=model_cfg,
        training_cfg=training_cfg,
        class_names=class_names,
        class_weights=None,
    )
    state = torch.load(checkpoint_path, map_location="cpu")
    module.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    module.eval()
    return module


def _load_conformal_thresholds(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


def _prepare_image_tensor(image_path: Path, dataset_cfg: Dict[str, Any]) -> torch.Tensor:
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    transform = build_transforms(dataset_cfg, split="test")
    tensor = transform(image=image)["image"].unsqueeze(0)
    return tensor


@hydra.main(config_path="../src/config", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))

    image_path = Path(cfg.get("image_path", "")).expanduser()
    checkpoint_path = Path(cfg.get("checkpoint_path", "")).expanduser()

    if not image_path.exists():
        raise FileNotFoundError("image_path must be provided and exist.")
    if not checkpoint_path.exists():
        raise FileNotFoundError("checkpoint_path must be provided and exist.")

    dataset_cfg = _to_dict(cfg.data.dataset)
    model_cfg = _to_dict(cfg.model)
    training_cfg = _to_dict(cfg.training)

    module = _load_module(checkpoint_path, model_cfg, training_cfg, dataset_cfg.get("class_names"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module.to(device)

    image_tensor = _prepare_image_tensor(image_path, dataset_cfg).to(device)

    with torch.no_grad():
        logits = module(image_tensor)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    class_names = dataset_cfg.get("class_names")
    probabilities = {name: float(probs[idx]) for idx, name in enumerate(class_names)}
    sorted_probs = dict(sorted(probabilities.items(), key=lambda item: item[1], reverse=True))

    print(f"Predictions for {image_path.name}:")
    for name, prob in sorted_probs.items():
        print(f"  {name:>20}: {prob:.4f}")

    conformal_path_value = cfg.get("conformal", {}).get("thresholds_path")
    if conformal_path_value:
        conformal_path = Path(conformal_path_value).expanduser()
        if conformal_path.exists():
            thresholds_payload = _load_conformal_thresholds(conformal_path)
            thresholds = thresholds_payload.get("thresholds", {})
            sets = predict_with_conformal(probs[np.newaxis, :], thresholds, class_names)
            prediction_set = sets[0]
            print("\nConformal prediction set (alpha={:.2f}, coverage≈{:.2f}):".format(
                thresholds_payload.get("alpha", 0.1), thresholds_payload.get("coverage", 1.0)
            ))
            for name, prob in prediction_set.items():
                print(f"  {name:>20}: {prob:.4f}")
            if len(prediction_set) > 1:
                print("  -> Abstain: review required")
        else:
            print(f"Conformal thresholds path not found: {conformal_path}")

    if cfg.get("conformal", {}).get("include_handcrafted", False):
        features = extract_features_from_path(image_path)
        feature_dict = {f"feature_{i}": float(val) for i, val in enumerate(features)}
        print("\nHandcrafted feature vector:")
        for key, value in feature_dict.items():
            print(f"  {key:>15}: {value:.4f}")


if __name__ == "__main__":
    main()

