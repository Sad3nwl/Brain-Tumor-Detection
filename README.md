# Brain Tumor Detection & Explainable AI using MobileNetV2

A deep learning project that classifies brain MRI images into **Tumor** and **No Tumor** using transfer learning with **MobileNetV2**. The project also uses **Grad-CAM** to visualize image regions that contribute to a prediction.

> **Note:** This is an educational machine-learning project, not a medical diagnostic tool. Its predictions must not be used for clinical decisions.

## Project Overview

- **Task:** Binary image classification — Tumor / No Tumor.
- **Model:** ImageNet-pretrained MobileNetV2 with a custom classification head.
- **Input:** RGB MRI images resized to 128 × 128 pixels.
- **Output:** A sigmoid probability converted to one of the two classes.
- **Explainability:** Grad-CAM heatmap overlay using the final convolutional layer (`Conv_1`) of MobileNetV2.

## Dataset

The project uses the [Brain Tumor Detection Dataset on Kaggle](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection).

The code expects the dataset to be extracted in this structure:

```text
archive/
└── Brain_Tumor_Datasets/
    ├── train/
    │   ├── no/
    │   └── yes/
    └── test/
        ├── no/
        └── yes/
```

- `no`: MRI images without a tumor.
- `yes`: MRI images with a tumor.

The training directory is split into **80% training** and **20% validation** using Keras' `validation_split`. The separate test directory is used for final evaluation.

## Model Architecture

The implementation in `main.py` uses:

1. **MobileNetV2** with ImageNet weights and `include_top=False`.
2. Fine-tuning of the last **30 layers** of the MobileNetV2 base; earlier layers are frozen.
3. **GlobalAveragePooling2D**.
4. A **Dense layer (128 units, ReLU)** with L2 regularization (`0.001`).
5. **Dropout (0.3)**.
6. A **Dense output layer (1 unit, sigmoid)** for binary classification.

The model is compiled with the Adam optimizer (learning rate **0.0001**) and binary cross-entropy loss.

## Training Configuration

| Parameter | Value |
|---|---:|
| Image size | 128 × 128 |
| Batch size | 32 |
| Maximum epochs | 20 |
| Validation split | 20% |
| Optimizer | Adam |
| Initial learning rate | 0.0001 |
| Loss | Binary cross-entropy |

Training images are preprocessed with MobileNetV2's `preprocess_input` and augmented using:

- Rotation (up to 15 degrees)
- Zoom (0.1)
- Horizontal flip
- Brightness adjustment (0.8–1.2)

The training process uses **EarlyStopping** (patience 3, restore best weights), **ModelCheckpoint** (saves the best validation-accuracy model as `best_brain_tumor_model.keras`) and **ReduceLROnPlateau** (factor 0.5, patience 2).

The script also calculates and plots the training-set image brightness distribution.

## Evaluation

After training, `main.py` evaluates the model on the test generator and reports:

- Test loss and accuracy
- Precision, recall and F1-score through `classification_report`
- Confusion matrix

The confusion matrix plot is saved as **`confusion_matrix.png`**. The script also displays a grid of sample test images with predicted and true labels, and saves the final trained model as **`brain_tumor_model.keras`**.

![Confusion Matrix](confusion_matrix.png)

## Grad-CAM Visualization

The separate `gradcam_vis.py` script loads `brain_tumor_model.keras`, computes gradients with respect to MobileNetV2's `Conv_1` feature maps, creates a heatmap, and overlays it on the selected MRI image.

The example image path in the script is:

```text
archive/Brain_Tumor_Datasets/test/yes/Te-me_0023.jpg
```

Change `img_path` in `gradcam_vis.py` if that exact image is not present in your local dataset.

## Repository Files

| File | Description |
|---|---|
| `main.py` | Data loading, preprocessing, model training, evaluation, and saving outputs |
| `gradcam_vis.py` | Grad-CAM heatmap generation and overlay visualization |
| `best_brain_tumor_model.keras` | Model checkpoint with the best validation accuracy |
| `brain_tumor_model.keras` | Saved trained model used by the Grad-CAM script |
| `confusion_matrix.png` | Confusion matrix plot generated during evaluation |

## Libraries & Frameworks

The following libraries are used in the project for image processing, deep learning, numerical operations, visualization, and model evaluation.

<p align="center">
  <img src="./assets/libraries.svg" alt="Libraries used: TensorFlow and Keras, OpenCV, NumPy, Matplotlib, and scikit-learn" width="100%" />
</p>

| Library | Purpose |
|---|---|
| **TensorFlow / Keras** | Building, training, and loading the MobileNetV2 model; image data generators and callbacks |
| **OpenCV (cv2)** | Reading MRI images, brightness analysis, resizing, and Grad-CAM heatmap overlays |
| **NumPy** | Numerical operations and image-array processing |
| **Matplotlib** | Plotting brightness distribution, training curves, confusion matrix, and Grad-CAM results |
| **scikit-learn** | Generating the classification report and confusion matrix |

### Installation

```bash
pip install tensorflow opencv-python numpy matplotlib scikit-learn
```

## How to Run

1. Download and extract the dataset using the directory structure shown above.
2. Install the required packages.
3. Run the training and evaluation pipeline:

   ```bash
   python main.py
   ```

4. After the model file has been created, run the Grad-CAM visualization:

   ```bash
   python gradcam_vis.py
   ```

## Project Team

- **Sadeen Abdelalrahman** — [@sad3nwl](https://github.com/sad3nwl)
- **Raneem Abuhawash** — [@raneem2205](https://github.com/raneem2205)
- **Aseel Mannoun** — [@ASEEL](https://github.com/ASEEL)
