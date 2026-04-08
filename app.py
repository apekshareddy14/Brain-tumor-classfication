from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image

from brain_tumor_system.artifacts import train_or_load_classifier
from brain_tumor_system.feature_extractor import build_feature_extractor
from brain_tumor_system.visualization import compute_gradcam_from_array, overlay_heatmap_on_array


st.set_page_config(page_title="Brain Tumor Detection", page_icon="B", layout="centered")


@st.cache_resource(show_spinner=True)
def load_models():
    """Load MobileNet and the trained SVM artifacts once per app session."""
    feature_model, embedding_model = build_feature_extractor()
    classifier, label_encoder = train_or_load_classifier(embedding_model)
    return feature_model, embedding_model, classifier, label_encoder


def to_binary_label(predicted_label: str) -> str:
    """Map the multiclass dataset labels to the requested tumor/no tumor output."""
    return "No Tumor" if predicted_label.lower() == "notumor" else "Tumor"


def read_uploaded_image(uploaded_file) -> np.ndarray:
    """Read the uploaded image into an RGB numpy array."""
    image = Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")
    return np.array(image)


def main() -> None:
    st.title("Brain Tumor Detection")
    st.caption("Upload an MRI image to predict tumor presence and view a Grad-CAM heatmap.")

    uploaded_file = st.file_uploader(
        "Upload MRI image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
    )

    if uploaded_file is None:
        st.info("Upload one MRI image to begin.")
        return

    rgb_image = read_uploaded_image(uploaded_file)

    with st.spinner("Loading model and running prediction..."):
        feature_model, embedding_model, classifier, label_encoder = load_models()
        display_image, cam, predicted_label = compute_gradcam_from_array(
            rgb_image,
            feature_model,
            embedding_model,
            classifier,
            label_encoder,
        )
        _, heatmap_overlay = overlay_heatmap_on_array(display_image, cam)

    binary_prediction = to_binary_label(predicted_label)

    st.subheader("Prediction")
    st.write(f"Result: **{binary_prediction}**")
    st.write(f"Detected class: **{predicted_label}**")

    st.subheader("Grad-CAM Heatmap")
    col1, col2 = st.columns(2)
    with col1:
        st.image(display_image, caption="Original MRI", use_container_width=True)
    with col2:
        st.image(heatmap_overlay, caption="Refined heatmap overlay", use_container_width=True)


if __name__ == "__main__":
    main()
