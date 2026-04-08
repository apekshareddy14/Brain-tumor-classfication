from typing import Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from tensorflow.keras.models import Model

from brain_tumor_system.classifier import get_linear_svm_weights
from brain_tumor_system.config import IMAGE_SIZE
from brain_tumor_system.data_loader import load_and_preprocess_image, preprocess_rgb_image


def refine_cam(
    cam: np.ndarray,
    rgb_image: np.ndarray,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    activation_percentile: float = 75.0,
) -> np.ndarray:
    """
    Clean up a CAM by smoothing it, suppressing weak activations, and masking background.

    This does not change the classifier prediction. It only makes the visual explanation
    easier to interpret on MRI images where skull edges and dark borders often dominate.
    """
    resized_image = cv2.resize(rgb_image, image_size, interpolation=cv2.INTER_AREA)
    grayscale = cv2.cvtColor(resized_image, cv2.COLOR_RGB2GRAY)

    refined_cam = cv2.resize(cam, image_size, interpolation=cv2.INTER_CUBIC)
    refined_cam = cv2.GaussianBlur(refined_cam, (0, 0), sigmaX=5, sigmaY=5)
    refined_cam = np.maximum(refined_cam, 0)
    refined_cam -= refined_cam.min()
    refined_cam /= refined_cam.max() + 1e-8

    brain_mask = (grayscale > 20).astype(np.float32)
    brain_mask = cv2.GaussianBlur(brain_mask, (0, 0), sigmaX=3, sigmaY=3)
    brain_mask = np.clip(brain_mask, 0.0, 1.0)

    activation_threshold = np.percentile(refined_cam, activation_percentile)
    refined_cam = np.where(refined_cam >= activation_threshold, refined_cam, 0.0)
    refined_cam *= brain_mask

    refined_cam -= refined_cam.min()
    refined_cam /= refined_cam.max() + 1e-8
    return refined_cam


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str]) -> None:
    """Display the confusion matrix as a heatmap."""
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    threshold = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    plt.tight_layout()
    plt.show()


def compute_gradcam_from_svm(
    image_path: str,
    feature_model: Model,
    embedding_model: Model,
    classifier: LinearSVC,
    label_encoder: LabelEncoder,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Compute a Grad-CAM-like activation map using the linear SVM weights.

    Because the SVM is trained on globally averaged MobileNet feature maps, the
    class score is a linear combination of those channels. This produces a
    lightweight heatmap without training extra deep layers.
    """
    preprocessed_image = load_and_preprocess_image(image_path)
    input_batch = np.expand_dims(preprocessed_image, axis=0)

    conv_maps = feature_model.predict(input_batch, verbose=0)[0]
    embedding = embedding_model.predict(input_batch, verbose=0)
    predicted_class_index = int(classifier.predict(embedding)[0])
    svm_weights = get_linear_svm_weights(classifier, predicted_class_index)

    cam = np.tensordot(conv_maps, svm_weights, axes=([2], [0]))
    cam = np.maximum(cam, 0)
    cam -= cam.min()
    cam /= cam.max() + 1e-8

    predicted_label = label_encoder.inverse_transform([predicted_class_index])[0]
    return preprocessed_image, cam, predicted_label


def compute_gradcam_from_array(
    rgb_image: np.ndarray,
    feature_model: Model,
    embedding_model: Model,
    classifier: LinearSVC,
    label_encoder: LabelEncoder,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Compute a Grad-CAM heatmap directly from an RGB image array."""
    display_image, normalized_image = preprocess_rgb_image(rgb_image)
    input_batch = np.expand_dims(normalized_image, axis=0)

    conv_maps = feature_model.predict(input_batch, verbose=0)[0]
    embedding = embedding_model.predict(input_batch, verbose=0)
    predicted_class_index = int(classifier.predict(embedding)[0])
    svm_weights = get_linear_svm_weights(classifier, predicted_class_index)

    cam = np.tensordot(conv_maps, svm_weights, axes=([2], [0]))
    cam = np.maximum(cam, 0)
    cam -= cam.min()
    cam /= cam.max() + 1e-8

    predicted_label = label_encoder.inverse_transform([predicted_class_index])[0]
    return display_image, cam, predicted_label


def overlay_heatmap(
    image_path: str,
    cam: np.ndarray,
    alpha: float = 0.4,
    image_size: Tuple[int, int] = IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Overlay the Grad-CAM heatmap on the original MRI image."""
    original_image = cv2.imread(image_path)
    if original_image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    original_image = cv2.resize(original_image, image_size, interpolation=cv2.INTER_AREA)

    heatmap = cv2.resize(cam, image_size, interpolation=cv2.INTER_CUBIC)
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(original_image, 1.0 - alpha, heatmap, alpha, 0)
    return original_image, overlay


def overlay_heatmap_on_array(
    rgb_image: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.35,
    image_size: Tuple[int, int] = IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Overlay the Grad-CAM heatmap on an RGB image already loaded in memory."""
    original_image = cv2.resize(rgb_image, image_size, interpolation=cv2.INTER_AREA)
    refined_cam = refine_cam(cam, original_image, image_size=image_size)
    heatmap = cv2.resize(refined_cam, image_size, interpolation=cv2.INTER_CUBIC)
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(original_image, 1.0 - alpha, heatmap, alpha, 0)
    return original_image, overlay


def show_gradcam_result(original_image: np.ndarray, overlay_image: np.ndarray, predicted_label: str) -> None:
    """Display the original MRI image and the Grad-CAM overlay."""
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(original_image)
    plt.title("Original MRI")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(overlay_image)
    plt.title(f"Grad-CAM: {predicted_label}")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
