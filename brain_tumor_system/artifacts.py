from typing import Tuple

import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from brain_tumor_system.classifier import train_svm_classifier
from brain_tumor_system.config import LABEL_ENCODER_PATH, MODEL_ARTIFACT_PATH, TRAIN_FEATURES_PATH, TRAIN_DIR
from brain_tumor_system.data_loader import collect_image_paths, get_class_names
from brain_tumor_system.feature_extractor import extract_features, save_features


def save_training_artifacts(classifier: LinearSVC, label_encoder: LabelEncoder) -> None:
    """Persist the trained classifier and label encoder for reuse in the app."""
    joblib.dump(classifier, MODEL_ARTIFACT_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)


def load_training_artifacts() -> Tuple[LinearSVC, LabelEncoder]:
    """Load the persisted classifier and label encoder."""
    classifier = joblib.load(MODEL_ARTIFACT_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    return classifier, label_encoder


def artifacts_exist() -> bool:
    """Check whether the app can reuse previously trained artifacts."""
    return MODEL_ARTIFACT_PATH.exists() and LABEL_ENCODER_PATH.exists()


def train_or_load_classifier(embedding_model) -> Tuple[LinearSVC, LabelEncoder]:
    """
    Train the classifier once and reuse it later.

    If saved artifacts exist, they are loaded immediately. Otherwise the function
    extracts training features, fits the SVM, and stores the results on disk.
    """
    if artifacts_exist():
        return load_training_artifacts()

    class_names = get_class_names(str(TRAIN_DIR))
    train_split = collect_image_paths(str(TRAIN_DIR), class_names)

    label_encoder = LabelEncoder()
    train_labels = label_encoder.fit_transform(train_split.labels)

    if TRAIN_FEATURES_PATH.exists():
        cached = np.load(TRAIN_FEATURES_PATH, allow_pickle=True)
        train_features = cached["features"]
    else:
        train_features = extract_features(train_split.image_paths, embedding_model)
        save_features(str(TRAIN_FEATURES_PATH), train_features, train_labels, train_split.image_paths)

    classifier = train_svm_classifier(train_features, train_labels)
    save_training_artifacts(classifier, label_encoder)
    return classifier, label_encoder
