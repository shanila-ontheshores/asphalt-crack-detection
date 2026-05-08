# Asphalt Crack Detection Using Transfer Learning and CNNs

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Task](https://img.shields.io/badge/Task-Binary%20Image%20Classification-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-SUT--Crack-lightgrey)

A deep learning project for **binary asphalt crack classification** using the **SUT-Crack** dataset. The project compares a partially fine-tuned ImageNet-pretrained VGG16, a VGG16 trained from scratch, and a lightweight custom CNN under the same train/validation/test setup.

<p align="center">
  <img src="assets/results/proposed_methodology.png" alt="Proposed methodology" width="850">
</p>

## Highlights

- Built an end-to-end image classification pipeline for asphalt crack detection.
- Used a highly imbalanced real-world dataset with **25,563 asphalt image tiles**.
- Compared **transfer learning**, **training from scratch**, and a **compact custom CNN baseline**.
- Evaluated using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.
- Best model: **VGG16 Pretrained**, reaching **0.99 accuracy**, **0.98 F1-score**, and **0.9995 ROC-AUC**.

## Problem Statement

Road-surface cracks can accelerate pavement deterioration and increase maintenance costs if they are not detected early. Manual inspection is slow, inconsistent, and difficult to scale. This project explores whether CNN-based models can classify asphalt surface tiles into:

- `With Crack`
- `Without Crack`

Because cracked samples are rare in the dataset, the project focuses heavily on **minority-class recall** instead of relying only on accuracy.

## Dataset

**Dataset:** SUT-Crack  
**Task:** Binary image classification  
**Total images:** 25,563  
**Source:** [Mendeley Data: SUT-Crack](https://data.mendeley.com/datasets/gsbmknrhkv/6)

| Split | With Crack | Without Crack | Total |
|---|---:|---:|---:|
| Overall | 1,886 | 23,677 | 25,563 |
| Training | 1,320 | 16,574 | 17,894 |
| Validation | 283 | 3,551 | 3,834 |
| Test | 283 | 3,552 | 3,835 |

<p align="center">
  <img src="assets/results/class_distribution.png" alt="Class distribution" width="780">
</p>

The dataset is highly imbalanced: only **7.4%** of the images contain cracks, while **92.6%** are non-cracked. This makes recall and confusion-matrix analysis especially important.

> The dataset is not included in this repository. Download it from the original source and place it in the expected directory before running the notebooks.

## Methodology

The pipeline follows a controlled experimental setup:

1. Load image tiles from class folders.
2. Apply controlled shuffling and stratified splitting.
3. Resize images:
   - `224 x 224` for VGG16 models
   - `200 x 200` for the custom CNN
4. Normalize pixel values.
5. Apply augmentation only on the training set.
6. Train three CNN-based models.
7. Evaluate on the held-out test set using multiple metrics.

### Data Augmentation

Training-only augmentation was used to improve generalization, especially for the minority crack class:

| Augmentation | Value |
|---|---|
| Horizontal flip | Enabled |
| Vertical flip | Enabled |
| Rotation | 15 degrees |
| Brightness range | 0.7 to 1.3 |
| Zoom | 0.10 |
| Width shift | 0.05 |
| Height shift | 0.05 |
| Shear | 5 degrees |

Validation and test images were **not augmented**.

## Model Architectures

### 1. VGG16 Pretrained

The best-performing model uses VGG16 initialized with ImageNet weights.

- Backbone: VGG16, `include_top=False`
- Input size: `224 x 224 x 3`
- Freeze ratio: first **65%** of convolutional layers frozen
- Fine-tuning: later convolutional layers + classifier head
- Classifier head:
  - Global Average Pooling
  - Batch Normalization
  - Dense layer with 256 units
  - L2 regularization
  - Dropout `0.4`
  - Sigmoid output

### 2. VGG16 From Scratch

This model uses the same VGG16 architecture and classification head, but all weights are initialized randomly.

- Backbone: VGG16 without ImageNet weights
- All layers trainable
- Same binary classification head as the pretrained model

### 3. Lightweight Custom CNN

The custom CNN was designed as a compact baseline with far fewer parameters than VGG16.

<p align="center">
  <img src="assets/results/custom_cnn_architecture.png" alt="Custom CNN architecture" width="420">
</p>

Architecture summary:

- Three convolutional blocks
- Filter progression: `32 -> 64 -> 128`
- Each block: Conv2D, Batch Normalization, ReLU, MaxPooling
- Global Average Pooling
- Dense layer with 128 units
- Dropout `0.3`
- Sigmoid output

| Model | Total Parameters | Trainable Parameters | Non-trainable Parameters |
|---|---:|---:|---:|
| VGG16 Pretrained | 14,848,321 | 11,931,649 | 2,916,672 |
| VGG16 From Scratch | 14,848,321 | 14,847,297 | 1,024 |
| Custom CNN | 110,785 | 110,337 | 448 |

## Results

### Performance Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **VGG16 Pretrained** | **0.99** | **0.97** | **0.99** | **0.98** | **0.9995** |
| VGG16 From Scratch | 0.97 | 0.97 | 0.83 | 0.89 | 0.9802 |
| Custom CNN | 0.96 | 0.87 | 0.85 | 0.86 | 0.9673 |

<p align="center">
  <img src="assets/results/model_performance_summary.png" alt="Model performance summary" width="850">
</p>

The pretrained VGG16 is the strongest model overall. Its crack-class recall is the most important result: it missed only **4 out of 283 cracked test images**.

### ROC Curve Comparison

<p align="center">
  <img src="assets/results/roc_curve_comparison.png" alt="ROC curve comparison" width="760">
</p>

The pretrained VGG16 achieved the highest ROC-AUC, indicating stronger separation between cracked and non-cracked image tiles across thresholds.

## Confusion Matrices

| Custom CNN | VGG16 Pretrained | VGG16 From Scratch |
|---|---|---|
| <img src="assets/results/confusion_matrix_custom_cnn.png" alt="Custom CNN confusion matrix" width="260"> | <img src="assets/results/confusion_matrix_vgg16_pretrained.png" alt="VGG16 pretrained confusion matrix" width="260"> | <img src="assets/results/confusion_matrix_vgg16_scratch.png" alt="VGG16 scratch confusion matrix" width="260"> |

### Error Pattern Summary

| Model | Correct Crack Predictions | Missed Cracks | False Alarms |
|---|---:|---:|---:|
| **VGG16 Pretrained** | **279** | **4** | 16 |
| VGG16 From Scratch | 189 | 94 | **6** |
| Custom CNN | 202 | 81 | 65 |

For a safety-sensitive crack-detection task, false negatives are especially important because they represent real cracks that the model missed. The pretrained VGG16 had the lowest missed-crack count.

## Training Behavior

### VGG16 Pretrained

<p align="center">
  <img src="assets/results/vgg16_pretrained_training_curves.png" alt="VGG16 pretrained training curves" width="760">
</p>

The pretrained model converged quickly and maintained a small train-validation gap, suggesting stable fine-tuning.

### VGG16 From Scratch

<p align="center">
  <img src="assets/results/vgg16_scratch_training_curves.png" alt="VGG16 scratch training curves" width="760">
</p>

The scratch model reached high accuracy but showed weaker recall on the crack class. This suggests the model learned majority-class patterns more easily than robust crack features.

### Custom CNN

<p align="center">
  <img src="assets/results/custom_cnn_training_curves.png" alt="Custom CNN training curves" width="760">
</p>

The custom CNN performed competitively for its size, but its validation behavior was less stable. It is useful as a lightweight baseline, but it would need stronger tuning before deployment.

<details>
<summary>View combined training curves</summary>

<p align="center">
  <img src="assets/results/all_training_curves.png" alt="Combined training curves" width="950">
</p>

</details>

## Key Findings

- **Transfer learning worked best.** ImageNet-pretrained VGG16 transferred useful low-level visual features such as edges, textures, and contrast patterns.
- **Accuracy alone is misleading.** The dataset is highly imbalanced, so recall, F1-score, ROC-AUC, and confusion matrices are necessary.
- **Recall matters most for crack detection.** Missing a crack is more costly than flagging a non-cracked tile for review.
- **The custom CNN is promising but unstable.** It achieved strong results with only ~110K parameters, but validation curves suggest early overfitting.
- **Training from scratch was weaker for crack recall.** VGG16 from scratch had good overall accuracy but missed more cracked images.

## Repository Structure

```text
asphalt-crack-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   └── results/
│       ├── proposed_methodology.png
│       ├── class_distribution.png
│       ├── model_performance_summary.png
│       ├── roc_curve_comparison.png
│       ├── confusion_matrix_custom_cnn.png
│       ├── confusion_matrix_vgg16_pretrained.png
│       ├── confusion_matrix_vgg16_scratch.png
│       ├── custom_cnn_architecture.png
│       ├── vgg16_pretrained_training_curves.png
│       ├── vgg16_scratch_training_curves.png
│       ├── custom_cnn_training_curves.png
│       └── all_training_curves.png
├── notebooks/
│   ├── Crack_Classification_CustomCNN.ipynb
│   └── Crack_Classification_VGG16.ipynb
└── report/
    └── CSC525_AI_Project_Asphalt_Crack_Detection.pdf
```

Large files such as the dataset, generated split folders, trained model checkpoints, and temporary outputs should not be committed.

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/asphalt-crack-detection.git
cd asphalt-crack-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download and Prepare the Dataset

Download the SUT-Crack dataset from Mendeley Data and unzip it. The notebooks expect this folder structure:

```text
/content/SUT-Crack (Tiles)/
├── With Crack/
└── Without Crack/
```

For Google Colab:

```python
from google.colab import drive
drive.mount('/content/drive')

!unzip '/content/drive/MyDrive/path_to_dataset/SUT-Crack (Tiles).zip' -d /content/
```

### 4. Run the Notebooks

Recommended order:

1. `notebooks/Crack_Classification_CustomCNN.ipynb`
2. `notebooks/Crack_Classification_VGG16.ipynb`

The notebooks create train/validation/test folders, train the models, save checkpoints, and generate evaluation plots.

## Dependencies

Main libraries:

- TensorFlow / Keras
- NumPy
- Matplotlib
- Seaborn
- scikit-learn

## Limitations

- The dataset contains image tiles, not full road-scene images.
- Tile-level classification can be easier than real-world crack localization in complete road images.
- The results are strong, but deployment would require external validation on unseen road conditions.
- The custom CNN showed early instability and needs further tuning.
- This project performs classification, not crack segmentation or pixel-level localization.

## Future Work

- Add external validation using another crack dataset.
- Add Grad-CAM or saliency-map visualizations for explainability.
- Tune the decision threshold to reduce false negatives.
- Compare with MobileNetV3, EfficientNet, ResNet50, or ConvNeXt-Tiny.
- Refactor notebooks into reusable Python scripts.
- Export the best model to TensorFlow Lite for edge/mobile deployment.
- Extend the project from tile classification to crack localization or segmentation.

## Authors

- Sabrina Masum Meem
- Jahanggir Hossain Setu

Course project for **CSC525: Artificial Intelligence and Knowledge-Based System** at Independent University, Bangladesh.
