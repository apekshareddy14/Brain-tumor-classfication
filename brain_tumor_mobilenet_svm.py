from sklearn.preprocessing import LabelEncoder

from brain_tumor_system.classifier import evaluate_model, train_svm_classifier
from brain_tumor_system.config import TEST_DIR, TEST_FEATURES_PATH, TRAIN_DIR, TRAIN_FEATURES_PATH
from brain_tumor_system.data_loader import collect_image_paths, get_class_names, select_visualization_sample
from brain_tumor_system.feature_extractor import build_feature_extractor, extract_features, save_features
from brain_tumor_system.visualization import (
    compute_gradcam_from_svm,
    overlay_heatmap,
    plot_confusion_matrix,
    show_gradcam_result,
)

def main() -> None:
    """
    End-to-end workflow:
    1. Load MRI image paths from Training and Testing folders.
    2. Preprocess images to 224x224 and normalize for MobileNet.
    3. Extract lightweight deep features with pretrained MobileNet.
    4. Save features for reuse.
    5. Train a linear SVM on extracted features.
    6. Evaluate with accuracy, precision, recall, and confusion matrix.
    7. Generate Grad-CAM visualization for a sample MRI image.
    """
    class_names = get_class_names(str(TRAIN_DIR))
    train_split = collect_image_paths(str(TRAIN_DIR), class_names)
    test_split = collect_image_paths(str(TEST_DIR), class_names)

    label_encoder = LabelEncoder()
    train_labels = label_encoder.fit_transform(train_split.labels)
    test_labels = label_encoder.transform(test_split.labels)

    feature_model, embedding_model = build_feature_extractor()

    print("Extracting training features...")
    train_features = extract_features(train_split.image_paths, embedding_model)

    print("Extracting testing features...")
    test_features = extract_features(test_split.image_paths, embedding_model)

    save_features(str(TRAIN_FEATURES_PATH), train_features, train_labels, train_split.image_paths)
    save_features(str(TEST_FEATURES_PATH), test_features, test_labels, test_split.image_paths)

    print("Training linear SVM...")
    classifier = train_svm_classifier(train_features, train_labels)

    print("Evaluating model...")
    metrics = evaluate_model(classifier, test_features, test_labels, class_names)
    plot_confusion_matrix(metrics["confusion_matrix"], class_names)

    sample_image_path = select_visualization_sample(test_split)
    _, cam, predicted_label = compute_gradcam_from_svm(
        sample_image_path,
        feature_model,
        embedding_model,
        classifier,
        label_encoder,
    )
    original_image, overlay_image = overlay_heatmap(sample_image_path, cam)
    show_gradcam_result(original_image, overlay_image, predicted_label)


if __name__ == "__main__":
    main()
