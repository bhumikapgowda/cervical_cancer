"""Train multiple backbones and assemble ensemble predictors for SIPaKMeD."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

import hydra
import numpy as np
import pytorch_lightning as pl
import yaml
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint

from src.data.datamodule import SipakmedDataModule
from src.evaluation import (
    SoftVotingEnsembler,
    StackingMetaLearner,
    classification_metrics,
    cohens_kappa,
    mcnemar_test,
)
from src.models.handcrafted import build_feature_matrix
from src.training.callbacks import build_callbacks
from src.training.lit_module import PapSmearLitModule
from src.utils.seed import seed_everything


def _to_dict(config_section: Any) -> Dict[str, Any]:
    return OmegaConf.to_container(config_section, resolve=True) if isinstance(config_section, DictConfig) else config_section


def _prepare_datamodule(cfg: DictConfig) -> SipakmedDataModule:
    dataset_cfg = _to_dict(cfg.dataset)
    dataloader_cfg = _to_dict(cfg.dataloader)
    datamodule = SipakmedDataModule(dataset_cfg, dataloader_cfg)
    datamodule.setup(stage="fit")
    datamodule.setup(stage="test")
    return datamodule


def _load_model_config(model_name: str) -> Dict[str, Any]:
    config_dir = Path(get_original_cwd()) / "src" / "config" / "model"
    config_path = config_dir / f"{model_name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Model config not found for {model_name}: {config_path}")
    model_cfg = OmegaConf.load(config_path)
    return _to_dict(model_cfg)


def _collect_predictions(predictions: List[Dict[str, Any]], key: str) -> np.ndarray:
    import torch

    tensors = [batch[key].detach().cpu() for batch in predictions]
    return torch.cat(tensors, dim=0).numpy()


def _collect_labels(predictions: List[Dict[str, Any]]) -> np.ndarray:
    import torch

    tensors = [batch["labels"].detach().cpu() for batch in predictions]
    return torch.cat(tensors, dim=0).numpy()


def _save_predictions(output_dir: Path, split: str, model_name: str, logits: np.ndarray, probs: np.ndarray, labels: np.ndarray) -> None:
    preds_dir = output_dir / "predictions" / split
    preds_dir.mkdir(parents=True, exist_ok=True)
    np.savez(preds_dir / f"{model_name}.npz", logits=logits, probs=probs, labels=labels)


def _save_metrics(output_dir: Path, results: Dict[str, Any]) -> None:
    metrics_path = output_dir / "metrics_summary.yaml"
    with metrics_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(results, f, sort_keys=True)


def _prepare_training_cfg(base_training_cfg: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    training_cfg = deepcopy(base_training_cfg)
    checkpoint_cfg = training_cfg.get("checkpoint", {})
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_cfg["dirpath"] = str(ckpt_dir)
    checkpoint_cfg.setdefault("filename", "{epoch:02d}-{val_f1_macro:.4f}")
    training_cfg["checkpoint"] = checkpoint_cfg

    logger_cfg = training_cfg.get("logger", {})
    tensorboard_cfg = logger_cfg.get("tensorboard", {})
    tensorboard_cfg.setdefault("enabled", True)
    tensorboard_cfg.setdefault("save_dir", str(run_dir / "tensorboard"))
    logger_cfg["tensorboard"] = tensorboard_cfg
    wandb_cfg = logger_cfg.get("wandb", {})
    wandb_cfg.setdefault("enabled", False)
    logger_cfg["wandb"] = wandb_cfg
    training_cfg["logger"] = logger_cfg
    return training_cfg


@hydra.main(version_base="1.3", config_path="../src/config", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))

    base_output_dir = Path(cfg.output_dir) / cfg.experiment_tag
    base_output_dir.mkdir(parents=True, exist_ok=True)

    base_training_cfg = _to_dict(cfg.training)
    trainer_cfg = _to_dict(cfg.training.get("trainer")) or {}

    ensemble_cfg = _to_dict(cfg.ensemble)
    base_models: List[str] = ensemble_cfg.get("base_models", [])
    if not base_models:
        raise ValueError("No base models specified in ensemble configuration.")

    reference_datamodule = _prepare_datamodule(cfg)
    class_names = reference_datamodule.get_class_names()

    val_labels_reference = None
    test_labels_reference = None

    val_logits: Dict[str, np.ndarray] = {}
    val_probs: Dict[str, np.ndarray] = {}
    test_logits: Dict[str, np.ndarray] = {}
    test_probs: Dict[str, np.ndarray] = {}

    metrics_summary: Dict[str, Dict[str, float]] = {}

    for model_name in base_models:
        run_dir = base_output_dir / model_name
        run_dir.mkdir(parents=True, exist_ok=True)

        model_cfg = _load_model_config(model_name)

        datamodule = _prepare_datamodule(cfg)

        training_cfg = _prepare_training_cfg(base_training_cfg, run_dir)
        lit_module = PapSmearLitModule(
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            class_names=class_names,
            class_weights=datamodule.get_class_weights(),
        )
        callbacks = build_callbacks(training_cfg, run_dir)
        loggers = []

        tb_cfg = training_cfg.get("logger", {}).get("tensorboard", {})
        if tb_cfg.get("enabled", True):
            loggers.append(pl.loggers.TensorBoardLogger(save_dir=tb_cfg.get("save_dir"), name=""))

        wandb_cfg = training_cfg.get("logger", {}).get("wandb", {})
        if wandb_cfg.get("enabled", False):
            from pytorch_lightning.loggers import WandbLogger

            loggers.append(
                WandbLogger(
                    project=wandb_cfg.get("project", cfg.project_name),
                    name=f"{cfg.experiment_tag}-{model_name}",
                    entity=wandb_cfg.get("entity"),
                    mode="offline" if wandb_cfg.get("offline", False) else "online",
                )
            )

        trainer = pl.Trainer(callbacks=callbacks, logger=loggers, default_root_dir=str(run_dir), **trainer_cfg)

        trainer.fit(lit_module, datamodule=datamodule)

        checkpoint_callbacks = [cb for cb in callbacks if isinstance(cb, ModelCheckpoint)]
        best_ckpt_path = checkpoint_callbacks[0].best_model_path if checkpoint_callbacks else None

        val_loader = datamodule.val_dataloader()
        test_loader = datamodule.test_dataloader()

        if val_loader is None:
            raise RuntimeError("Validation split is required for ensemble training.")

        val_outputs = trainer.predict(lit_module, dataloaders=val_loader, ckpt_path=best_ckpt_path or "best")
        val_logits_arr = _collect_predictions(val_outputs, "logits")
        val_probs_arr = _collect_predictions(val_outputs, "probs")
        labels = _collect_labels(val_outputs)

        if val_labels_reference is None:
            val_labels_reference = labels
        else:
            if not np.array_equal(val_labels_reference, labels):
                raise ValueError("Validation labels mismatch across models. Ensure deterministic splits.")

        val_logits[model_name] = val_logits_arr
        val_probs[model_name] = val_probs_arr

        if test_loader is not None:
            test_outputs = trainer.predict(lit_module, dataloaders=test_loader, ckpt_path=best_ckpt_path or "best")
            test_logits_arr = _collect_predictions(test_outputs, "logits")
            test_probs_arr = _collect_predictions(test_outputs, "probs")
            test_labels = _collect_labels(test_outputs)

            if test_labels_reference is None:
                test_labels_reference = test_labels
            else:
                if not np.array_equal(test_labels_reference, test_labels):
                    raise ValueError("Test labels mismatch across models.")

            test_logits[model_name] = test_logits_arr
            test_probs[model_name] = test_probs_arr

            _save_predictions(run_dir, "test", model_name, test_logits_arr, test_probs_arr, test_labels)

        _save_predictions(run_dir, "val", model_name, val_logits_arr, val_probs_arr, labels)

        val_preds = np.argmax(val_probs_arr, axis=1)
        metrics_summary[f"{model_name}_val"] = classification_metrics(labels, val_preds, val_probs_arr, class_names)

        if test_loader is not None:
            test_preds = np.argmax(test_probs_arr, axis=1)
            metrics_summary[f"{model_name}_test"] = classification_metrics(test_labels, test_preds, test_probs_arr, class_names)

    if val_labels_reference is None:
        raise RuntimeError("No validation labels collected; cannot form ensemble.")

    statistics_summary: Dict[str, Dict[str, float]] = {}
    best_base_name = max(base_models, key=lambda name: metrics_summary[f"{name}_val"]["f1_macro"])
    best_val_preds = np.argmax(val_probs[best_base_name], axis=1)

    soft_voter = SoftVotingEnsembler(weights=ensemble_cfg.get("weights", {}))
    val_soft_probs = soft_voter.predict_proba(val_probs)
    val_soft_preds = np.argmax(val_soft_probs, axis=1)
    metrics_summary["ensemble_soft_val"] = classification_metrics(val_labels_reference, val_soft_preds, val_soft_probs, class_names)
    stats_soft_val = mcnemar_test(val_labels_reference, best_val_preds, val_soft_preds)
    stats_soft_val["cohens_kappa"] = cohens_kappa(best_val_preds, val_soft_preds)
    statistics_summary["soft_vs_best_val"] = stats_soft_val

    if test_probs:
        test_soft_probs = soft_voter.predict_proba(test_probs)
        test_soft_preds = np.argmax(test_soft_probs, axis=1)
        metrics_summary["ensemble_soft_test"] = classification_metrics(test_labels_reference, test_soft_preds, test_soft_probs, class_names)
        best_test_preds = np.argmax(test_probs[best_base_name], axis=1)
        stats_soft_test = mcnemar_test(test_labels_reference, best_test_preds, test_soft_preds)
        stats_soft_test["cohens_kappa"] = cohens_kappa(best_test_preds, test_soft_preds)
        statistics_summary["soft_vs_best_test"] = stats_soft_test

    if ensemble_cfg.get("meta_learner", {}).get("enabled", False):
        meta_params = ensemble_cfg.get("meta_learner", {}).get("params", {})
        meta_learner = StackingMetaLearner(**meta_params)

        handcrafted_features_val = None
        handcrafted_features_test = None

        if ensemble_cfg.get("use_handcrafted_features", True):
            val_dataset = reference_datamodule.val_dataset
            if val_dataset is None:
                raise RuntimeError("Validation dataset missing in reference datamodule.")
            handcrafted_features_val = build_feature_matrix(val_dataset.samples)

            if test_probs:
                test_dataset = reference_datamodule.test_dataset
                if test_dataset is None:
                    raise RuntimeError("Test dataset missing in reference datamodule.")
                handcrafted_features_test = build_feature_matrix(test_dataset.samples)

        model_val_logits_sequence = [val_logits[name] for name in base_models]
        meta_learner.fit(model_val_logits_sequence, val_labels_reference, handcrafted_features_val)

        val_meta_probs = meta_learner.predict_proba(model_val_logits_sequence, handcrafted_features_val)
        val_meta_preds = np.argmax(val_meta_probs, axis=1)
        metrics_summary["ensemble_meta_val"] = classification_metrics(val_labels_reference, val_meta_preds, val_meta_probs, class_names)
        stats_meta_val = mcnemar_test(val_labels_reference, best_val_preds, val_meta_preds)
        stats_meta_val["cohens_kappa"] = cohens_kappa(best_val_preds, val_meta_preds)
        statistics_summary["meta_vs_best_val"] = stats_meta_val

        if test_probs:
            model_test_logits_sequence = [test_logits[name] for name in base_models]
            test_meta_probs = meta_learner.predict_proba(model_test_logits_sequence, handcrafted_features_test)
            test_meta_preds = np.argmax(test_meta_probs, axis=1)
            metrics_summary["ensemble_meta_test"] = classification_metrics(test_labels_reference, test_meta_preds, test_meta_probs, class_names)
            stats_meta_test = mcnemar_test(test_labels_reference, best_test_preds, test_meta_preds)
            stats_meta_test["cohens_kappa"] = cohens_kappa(best_test_preds, test_meta_preds)
            statistics_summary["meta_vs_best_test"] = stats_meta_test

    results_payload: Dict[str, Any] = {"metrics": metrics_summary}
    if statistics_summary:
        results_payload["statistics"] = statistics_summary

    _save_metrics(base_output_dir, results_payload)


if __name__ == "__main__":
    main()

