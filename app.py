"""Streamlit front-end for Pap smear ensemble inference with uncertainty."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import streamlit as st
import yaml
from PIL import Image
import pandas as pd

from src.evaluation.inference import InferenceEngine, PredictionOutput


CONFIG_ROOT = Path(__file__).resolve().parent.parent / "src" / "config"
DATA_CONFIG_DIR = CONFIG_ROOT / "data"
MODEL_CONFIG_DIR = CONFIG_ROOT / "model"
TRAINING_CONFIG_DIR = CONFIG_ROOT / "training"


def load_yaml(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dataset_config(mode: str) -> Tuple[Dict, Dict]:
    base_cfg = load_yaml(DATA_CONFIG_DIR / "sipakmed.yaml")
    dataset_cfg = dict(base_cfg.get("dataset", {}))
    dataloader_cfg = dict(base_cfg.get("dataloader", {}))

    if mode == "Binary (Normal vs Abnormal)":
        binary_cfg = load_yaml(DATA_CONFIG_DIR / "sipakmed_binary.yaml")
        dataset_cfg.update(binary_cfg.get("dataset", {}))

    return dataset_cfg, dataloader_cfg


def load_model_config(model_name: str) -> Dict:
    path = MODEL_CONFIG_DIR / f"{model_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Model config '{model_name}' not found at {path}")
    return load_yaml(path)


def load_training_config() -> Dict:
    return load_yaml(TRAINING_CONFIG_DIR / "default.yaml")


def read_conformal_thresholds(path: Optional[str]) -> Optional[Dict[str, float]]:
    if not path:
        return None
    thresholds_path = Path(path).expanduser()
    if not thresholds_path.exists():
        st.warning(f"Conformal thresholds file not found: {thresholds_path}")
        return None
    payload = load_yaml(thresholds_path)
    return payload.get("thresholds")


def ensure_engine(mode: str, model_name: str, checkpoint_path: str, cache_key: str) -> Optional[InferenceEngine]:
    if not checkpoint_path:
        st.warning("Provide a checkpoint path to run inference.")
        return None

    dataset_cfg, _ = load_dataset_config(mode)
    model_cfg = load_model_config(model_name)
    training_cfg = load_training_config()

    engine_needs_refresh = False
    if "engine_key" not in st.session_state or st.session_state.engine_key != cache_key:
        engine_needs_refresh = True

    if engine_needs_refresh:
        engine = InferenceEngine(dataset_cfg=dataset_cfg, model_cfg=model_cfg, training_cfg=training_cfg)
        try:
            engine.load_checkpoint(Path(checkpoint_path))
        except FileNotFoundError as exc:
            st.error(str(exc))
            return None
        st.session_state.engine = engine
        st.session_state.engine_key = cache_key
        st.session_state.dataset_cfg = dataset_cfg
    else:
        engine = st.session_state.engine
        st.session_state.dataset_cfg = dataset_cfg

    return engine


def display_results(result: PredictionOutput) -> None:
    st.subheader("Model Probabilities")
    prob_df = pd.DataFrame(
        {"class": list(result.probabilities.keys()), "probability": list(result.probabilities.values())}
    ).set_index("class")
    st.bar_chart(prob_df)

    st.markdown(
        f"**Top prediction:** `{result.top_class}` with probability **{result.top_probability:.3f}**"
    )

    if result.conformal_set is not None:
        st.subheader("Conformal Prediction Set")
        if result.abstain:
            st.warning(
                "Model is uncertain and recommends manual review. The following classes remain plausible: "
                + ", ".join(f"{cls} ({prob:.3f})" for cls, prob in result.conformal_set.items())
            )
        else:
            cls, prob = next(iter(result.conformal_set.items()))
            st.success(f"Conformal set yields single class `{cls}` with probability {prob:.3f}.")

    if result.handcrafted_features is not None:
        st.subheader("Handcrafted Morphology Features")
        st.json(result.handcrafted_features)


def main() -> None:
    st.set_page_config(page_title="Pap Smear Ensemble Inference", layout="wide")
    st.title("Pap Smear Ensemble Inference & Uncertainty Dashboard")
    st.write(
        "Upload a single-cell Pap smear image to obtain ensemble predictions, conformal uncertainty estimates, "
        "and optional handcrafted feature descriptors."
    )

    with st.sidebar:
        st.header("Configuration")
        mode = st.selectbox("Dataset mode", ["Standard 5-class", "Binary (Normal vs Abnormal)"])

        model_options = sorted(p.stem for p in MODEL_CONFIG_DIR.glob("*.yaml"))
        model_name = st.selectbox("Model architecture", model_options, index=model_options.index("resnet50") if "resnet50" in model_options else 0)

        checkpoint_path = st.text_input("Checkpoint path", help="Path to a .ckpt or .pth file")
        conformal_path = st.text_input("Conformal thresholds file (optional)")
        include_handcrafted = st.checkbox("Show handcrafted features", value=False)

    uploaded_file = st.file_uploader("Upload BMP/PNG/JPG cell image", type=["bmp", "png", "jpg", "jpeg"]) 

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)

        st.image(image, caption="Uploaded cell", use_column_width=False, width=256)

        cache_key = f"{mode}|{model_name}|{checkpoint_path}"
        engine = ensure_engine(mode, model_name, checkpoint_path, cache_key)

        if engine is not None:
            thresholds = read_conformal_thresholds(conformal_path)
            try:
                result = engine.predict(
                    image_rgb=image_array,
                    conformal_thresholds=thresholds,
                    return_handcrafted=include_handcrafted,
                )
            except Exception as exc:  # pylint: disable=broad-except
                st.error(f"Failed to run inference: {exc}")
            else:
                display_results(result)

    st.markdown("---")
    st.caption(
        "Ensure checkpoints and conformal thresholds are generated via the training scripts before using this interface."
    )


if __name__ == "__main__":
    main()

