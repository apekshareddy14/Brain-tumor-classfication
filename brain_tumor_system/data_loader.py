from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet import preprocess_input

from brain_tumor_system.config import IMAGE_SIZE, VALID_EXTENSIONS


@dataclass
class DatasetSplit:
    image_paths: List[str]
    labels: np.ndarray


def get_class_names(data_dir: str) -> List[str]:
    """Read class names from subfolders and return them in sorted order."""
    root = Path(data_dir)
    class_names = sorted(
        [item.name for item in root.iterdir() if item.is_dir() and not item.name.startswith(".")]
    )
    if not class_names:
        raise ValueError(f"No class folders were found in: {data_dir}")
    return class_names


def collect_image_paths(data_dir: str, class_names: Sequence[str]) -> DatasetSplit:
    """Collect image paths and their matching labels."""
    image_paths: List[str] = []
    labels: List[str] = []

    for class_name in class_names:
        class_dir = Path(data_dir) / class_name
        if not class_dir.exists():
            continue

        for file_path in sorted(class_dir.iterdir()):
            if file_path.suffix.lower() in VALID_EXTENSIONS:
                image_paths.append(str(file_path))
                labels.append(class_name)

    if not image_paths:
        raise ValueError(f"No MRI images were found in: {data_dir}")

    return DatasetSplit(image_paths=image_paths, labels=np.array(labels))


def load_and_preprocess_image(
    image_path: str,
    image_size: Tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Load a single MRI image, resize it, and normalize it for MobileNet."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32)
    return preprocess_input(image)


def preprocess_rgb_image(
    image: np.ndarray,
    image_size: Tuple[int, int] = IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize an RGB image and prepare both display and MobileNet-ready versions."""
    resized_image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    display_image = resized_image.astype(np.uint8)
    normalized_image = preprocess_input(resized_image.astype(np.float32))
    return display_image, normalized_image


def select_visualization_sample(test_split: DatasetSplit) -> str:
    """Prefer a tumor image for Grad-CAM visualization when one is available."""
    for image_path, label in zip(test_split.image_paths, test_split.labels):
        if str(label).lower() != "notumor":
            return image_path
    return test_split.image_paths[0]
