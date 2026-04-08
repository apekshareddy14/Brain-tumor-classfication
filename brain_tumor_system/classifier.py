from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC


def train_svm_classifier(train_features: np.ndarray, train_labels: np.ndarray) -> LinearSVC:
    """Train a lightweight linear SVM on top of MobileNet features."""
    classifier = LinearSVC(C=1.0, max_iter=5000, dual=False)
    classifier.fit(train_features, train_labels)
    return classifier


def evaluate_model(
    classifier: LinearSVC,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, np.ndarray]:
    """Compute core evaluation metrics for the SVM classifier."""
    predictions = classifier.predict(test_features)

    accuracy = accuracy_score(test_labels, predictions)
    precision = precision_score(test_labels, predictions, average="weighted", zero_division=0)
    recall = recall_score(test_labels, predictions, average="weighted", zero_division=0)
    cm = confusion_matrix(test_labels, predictions)
    report = classification_report(
        test_labels,
        predictions,
        target_names=class_names,
        zero_division=0,
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print("\nClassification Report:")
    print(report)
    print("Confusion Matrix:")
    print(cm)

    return {
        "predictions": predictions,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": cm,
    }


def get_linear_svm_weights(classifier: LinearSVC, predicted_class_index: int) -> np.ndarray:
    """
    Return class-specific weights for Grad-CAM.

    For binary classification, LinearSVC stores a single separating hyperplane.
    We flip the sign for class 0 so each class still gets a meaningful weight vector.
    """
    if classifier.coef_.shape[0] == 1:
        return classifier.coef_[0] if predicted_class_index == 1 else -classifier.coef_[0]
    return classifier.coef_[predicted_class_index]
