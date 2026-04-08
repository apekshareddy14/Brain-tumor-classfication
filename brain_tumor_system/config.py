from pathlib import Path


IMAGE_SIZE = (224, 224)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

TRAIN_DIR = Path(r"C:\Users\akshi\OneDrive\Desktop\minorproject\archive\Training")
TEST_DIR = Path(r"C:\Users\akshi\OneDrive\Desktop\minorproject\archive\Testing")

TRAIN_FEATURES_PATH = Path("train_features.npz")
TEST_FEATURES_PATH = Path("test_features.npz")
MODEL_ARTIFACT_PATH = Path("svm_classifier.joblib")
LABEL_ENCODER_PATH = Path("label_encoder.joblib")
