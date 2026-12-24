"""Reusable inference and Grad-CAM utilities for the local Streamlit app.

The preprocessing and nested-base Grad-CAM path mirror the verified Phase 6
implementation. Uploaded images preserve TensorFlow decoder pixel orientation
and do not receive an implicit EXIF rotation, so the app and Phase 6 use the
same orientation behavior.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image

IMAGE_SIZE = (224, 224)
EXPECTED_CLASSES = 15
SUPPORTED_FORMATS = ("jpg", "jpeg", "png", "webp")
DEFAULT_MAX_UPLOAD_MB = 10


class InputValidationError(ValueError):
    """A user-correctable uploaded-image problem."""


def read_label_mapping(path: Path) -> dict[int, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    mapping = {int(row["class_index"]): row["class_name"] for row in rows}
    if len(mapping) != EXPECTED_CLASSES or sorted(mapping) != list(range(EXPECTED_CLASSES)):
        raise ValueError(f"Expected stable class indices 0..{EXPECTED_CLASSES - 1}; found {sorted(mapping)}")
    if len(set(mapping.values())) != EXPECTED_CLASSES:
        raise ValueError("Label mapping contains duplicate class names")
    return mapping


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def readable_class_name(class_name: str) -> str:
    """Make the dataset name readable without changing the model mapping."""
    if "___" in class_name:
        plant, condition = class_name.split("___", 1)
    else:
        plant, condition = class_name, ""
    plant = plant.replace("__", " ").replace("_", " ").strip()
    condition = condition.replace("__", " ").replace("_", " ").strip()
    return f"{plant} — {condition}" if condition else plant


def is_healthy(class_name: str) -> bool:
    return "healthy" in class_name.lower()


def load_uploaded_image(payload: bytes | bytearray | BinaryIO, max_bytes: int) -> Image.Image:
    if hasattr(payload, "read"):
        payload = payload.read()
    raw = bytes(payload)
    if not raw:
        raise InputValidationError("The uploaded file is empty.")
    if len(raw) > max_bytes:
        raise InputValidationError(f"The file is larger than the {max_bytes / 1024**2:.0f} MB upload limit.")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            # Preserve decoded pixel orientation. This intentionally matches
            # Phase 6's tf.io.decode_image behavior; EXIF rotation is not
            # applied implicitly.
            image = source.convert("RGB")
            image.load()
    except (OSError, ValueError) as exc:
        raise InputValidationError("The file could not be read as a supported image.") from exc
    return image


def preprocess_pil_image(tf, image: Image.Image):
    """Preprocess an already decoded RGB image using the Phase 6 transforms."""
    rgb = image.convert("RGB")
    array = np.asarray(rgb)
    tensor = tf.convert_to_tensor(array, dtype=tf.float32)
    tensor = tf.image.resize(tensor, IMAGE_SIZE, method="bilinear", antialias=False)
    return tf.keras.applications.mobilenet_v2.preprocess_input(tensor)


def preprocess_bytes(tf, raw: bytes):
    """Decode original bytes exactly as the Phase 6 manifest evaluator did."""
    tensor = tf.io.decode_image(raw, channels=3, expand_animations=False)
    tensor.set_shape([None, None, 3])
    tensor = tf.image.resize(tensor, IMAGE_SIZE, method="bilinear", antialias=False)
    tensor = tf.cast(tensor, tf.float32)
    return tf.keras.applications.mobilenet_v2.preprocess_input(tensor)


def _find_mobile_base(tf, model):
    candidates = []
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            convs = [child for child in layer.layers if isinstance(child, tf.keras.layers.Conv2D)]
            if convs:
                candidates.append((layer, convs[-1]))
    if not candidates:
        raise ValueError("The saved model has no nested convolutional base for Grad-CAM")
    base, target = candidates[0]
    if len(base.output.shape) != 4:
        raise ValueError(f"Grad-CAM base output is not a feature map: {base.output.shape}")
    return base, target


def _gradcam_forward(model, base):
    base_position = next(index for index, layer in enumerate(model.layers) if layer is base)
    head = model.layers[base_position + 1:]

    def forward(images):
        features = base(images, training=False)
        scores = features
        for layer in head:
            scores = layer(scores, training=False)
        return features, scores

    return forward


@dataclass
class Prediction:
    class_index: int
    class_name: str
    display_name: str
    confidence: float
    probabilities: np.ndarray
    oriented_rgb: Image.Image


@dataclass
class GradCAMResult:
    heatmap: np.ndarray
    overlay: Image.Image
    target_layer: str


class PlantDiseasePredictor:
    """One loaded checkpoint with reusable prediction and Grad-CAM methods."""

    def __init__(self, checkpoint_path: Path, mapping_path: Path, artifact_hashes_path: Path | None = None):
        import tensorflow as tf

        self.tf = tf
        self.checkpoint_path = checkpoint_path.resolve()
        self.mapping_path = mapping_path.resolve()
        self.mapping = read_label_mapping(self.mapping_path)
        if artifact_hashes_path and artifact_hashes_path.is_file():
            recorded = json.loads(artifact_hashes_path.read_text(encoding="utf-8")).get("checkpoint_sha256")
            actual = sha256_file(self.checkpoint_path)
            if recorded and recorded != actual:
                raise ValueError("Checkpoint SHA-256 does not match the recorded Phase 6 artifact hash")
        self.model = tf.keras.models.load_model(self.checkpoint_path, compile=False)
        if int(self.model.output_shape[-1]) != len(self.mapping):
            raise ValueError("Checkpoint output width does not match the stable 15-class mapping")
        model_classes = [type(layer).__name__ for layer in self.model.layers]
        if any(name in {"Rescaling", "Normalization"} for name in model_classes):
            raise ValueError("Model contains a preprocessing layer; refusing possible double preprocessing")
        self.base, self.target_layer = _find_mobile_base(tf, self.model)
        self._gradcam_forward = _gradcam_forward(self.model, self.base)

    @property
    def class_names(self) -> list[str]:
        return [self.mapping[index] for index in range(len(self.mapping))]

    @property
    def target_layer_name(self) -> str:
        return self.target_layer.name

    def predict(self, image: Image.Image) -> Prediction:
        oriented = image.convert("RGB")
        prepared = preprocess_pil_image(self.tf, oriented)
        return self._predict_prepared(prepared, oriented)

    def predict_bytes(self, raw: bytes, preview_image: Image.Image | None = None) -> Prediction:
        oriented = (preview_image or load_uploaded_image(raw, len(raw))).convert("RGB")
        prepared = preprocess_bytes(self.tf, raw)
        return self._predict_prepared(prepared, oriented)

    def _predict_prepared(self, prepared, oriented: Image.Image) -> Prediction:
        probabilities = self.model(self.tf.expand_dims(prepared, 0), training=False).numpy()[0]
        if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1.0, atol=1e-4):
            raise RuntimeError("The model returned invalid probabilities")
        class_index = int(np.argmax(probabilities))
        class_name = self.mapping[class_index]
        return Prediction(class_index, class_name, readable_class_name(class_name), float(probabilities[class_index]), probabilities, oriented)

    def gradcam(self, image: Image.Image, class_index: int | None = None) -> GradCAMResult:
        oriented = image.convert("RGB")
        prepared = preprocess_pil_image(self.tf, oriented)
        return self._gradcam_prepared(prepared, oriented, class_index)

    def gradcam_bytes(self, raw: bytes, class_index: int | None = None, preview_image: Image.Image | None = None) -> GradCAMResult:
        oriented = (preview_image or load_uploaded_image(raw, len(raw))).convert("RGB")
        prepared = preprocess_bytes(self.tf, raw)
        return self._gradcam_prepared(prepared, oriented, class_index)

    def _gradcam_prepared(self, prepared, oriented: Image.Image, class_index: int | None) -> GradCAMResult:
        with self.tf.GradientTape() as tape:
            feature_maps, scores = self._gradcam_forward(self.tf.expand_dims(prepared, 0))
            selected = int(np.argmax(scores[0])) if class_index is None else int(class_index)
            score = scores[:, selected]
        gradients = tape.gradient(score, feature_maps)
        if gradients is None:
            raise RuntimeError("Grad-CAM gradients were unavailable")
        weights = self.tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        heatmap = self.tf.reduce_sum(weights * feature_maps, axis=-1)[0]
        heatmap = self.tf.maximum(heatmap, 0)
        heatmap = heatmap / (self.tf.reduce_max(heatmap) + self.tf.keras.backend.epsilon())
        heatmap = self.tf.image.resize(heatmap[..., self.tf.newaxis], (oriented.height, oriented.width))[..., 0].numpy()
        if not np.isfinite(heatmap).all():
            raise RuntimeError("Grad-CAM produced a non-finite heatmap")
        overlay = make_overlay(oriented, heatmap)
        return GradCAMResult(heatmap, overlay, self.target_layer_name)


def make_overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.42) -> Image.Image:
    from matplotlib import colormaps

    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    color = (colormaps["jet"](np.clip(heatmap, 0.0, 1.0))[..., :3] * 255.0).astype(np.float32)
    blended = np.clip((1.0 - alpha) * base + alpha * color, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)
