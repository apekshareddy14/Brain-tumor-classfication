# Brain Tumor Classification

A lightweight brain tumor detection project built with:

- MobileNet for feature extraction
- SVM for classification
- Grad-CAM for explainability
- Streamlit for the web interface

The system works on brain MRI images and supports both:

- a Python training and evaluation pipeline
- a simple Streamlit app for image upload and prediction

## Features

- Preprocesses MRI images to `224 x 224`
- Uses pretrained `MobileNet` without the top layer
- Extracts deep features and trains a lightweight `LinearSVC`
- Evaluates performance using accuracy, precision, recall, and confusion matrix
- Displays Grad-CAM heatmaps for visual explanation
- Provides a clean Streamlit UI for upload and prediction

## Project Structure

```text
Brain-tumor-classfication/
|-- app.py
|-- brain_tumor_mobilenet_svm.py
|-- brain_tumor_system/
|   |-- __init__.py
|   |-- artifacts.py
|   |-- classifier.py
|   |-- config.py
|   |-- data_loader.py
|   |-- feature_extractor.py
|   |-- visualization.py
|-- .gitignore
|-- README.md
```

## Dataset

The current code is configured for this dataset layout:

```text
archive/
|-- Training/
|   |-- glioma/
|   |-- meningioma/
|   |-- notumor/
|   |-- pituitary/
|-- Testing/
|   |-- glioma/
|   |-- meningioma/
|   |-- notumor/
|   |-- pituitary/
```

Update the paths in [brain_tumor_system/config.py](C:\Users\akshi\OneDrive\Documents\New%20project\brain_tumor_system\config.py) if your dataset is stored somewhere else.

## Installation

Create and activate a virtual environment if you want:

```powershell
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```powershell
pip install tensorflow opencv-python matplotlib scikit-learn numpy streamlit pillow joblib
```

## Run The Training Pipeline

This script:

- loads the MRI dataset
- extracts MobileNet features
- trains the SVM
- evaluates the model
- shows confusion matrix and Grad-CAM output

Run:

```powershell
python brain_tumor_mobilenet_svm.py
```

## Run The Streamlit App

Launch the web app:

```powershell
streamlit run app.py
```

If `streamlit` is not recognized:

```powershell
python -m streamlit run app.py
```

## Streamlit App Features

- Upload an MRI image
- Predict `Tumor` or `No Tumor`
- Show detected class:
  `glioma`, `meningioma`, `pituitary`, or `notumor`
- Display a Grad-CAM heatmap overlay

## Notes

- The classifier is lightweight because MobileNet is frozen and only the SVM is trained.
- The Grad-CAM visualization is based on MobileNet feature maps combined with linear SVM weights.
- Tumor localization may be approximate because the classifier is not trained end-to-end as a segmentation model.

## Example Output

- Accuracy around `96%` on the current test split
- Strong separation for `notumor`
- Some confusion between `glioma` and `meningioma`

## Author

Built as a lightweight hybrid brain tumor detection system using Python, TensorFlow, scikit-learn, OpenCV, matplotlib, and Streamlit.
