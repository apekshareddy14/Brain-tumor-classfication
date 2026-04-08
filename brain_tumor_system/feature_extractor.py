from typing import List, Sequence, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.models import Model

from brain_tumor_system.config import IMAGE_SIZE
from brain_tumor_system.data_loader import load_and_preprocess_image


def build_feature_extractor() -> Tuple[Model, Model]:
    """Create MobileNet and expose both convolution maps and pooled embeddings."""
    try:
        base_model = MobileNet(
            weights="imagenet",
            include_top=False,
            input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to load pretrained MobileNet weights. "
            "Make sure TensorFlow can access the ImageNet checkpoint cache."
        ) from exc

    base_model.trainable = False

    feature_model = Model(
        inputs=base_model.input,
        outputs=base_model.output,
        name="mobilenet_feature_maps",
    )

    pooled_output = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(feature_model.output)
    embedding_model = Model(
        inputs=feature_model.input,
        outputs=pooled_output,
        name="mobilenet_embeddings",
    )
    return feature_model, embedding_model


def extract_features(
    image_paths: Sequence[str],
    embedding_model: Model,
    batch_size: int = 32,
) -> np.ndarray:
    """Extract MobileNet embeddings in batches to keep memory usage low."""
    features: List[np.ndarray] = []

    for start_index in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start_index : start_index + batch_size]
        batch_images = np.array([load_and_preprocess_image(path) for path in batch_paths], dtype=np.float32)
        batch_features = embedding_model.predict(batch_images, verbose=0)
        features.append(batch_features)

    return np.vstack(features)


def save_features(output_path: str, features: np.ndarray, labels: np.ndarray, image_paths: Sequence[str]) -> None:
    """Save extracted features so they can be reused without rerunning MobileNet."""
    np.savez_compressed(
        output_path,
        features=features,
        labels=labels,
        image_paths=np.array(image_paths),
    )
