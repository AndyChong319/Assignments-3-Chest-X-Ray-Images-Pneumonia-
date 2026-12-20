# Assignments-3-Chest-X-Ray-Images-Pneumonia-
## 1. Project Overview

This project implements a deep learning approach to classify chest X-ray images into two categories:
```
  NORMAL – Chest X-ray images without pneumonia.

  PNEUMONIA – Chest X-ray images showing pneumonia.
```
The project compares three pretrained Convolutional Neural Network (CNN) architectures and applies Explainable AI (XAI) techniques to understand how the selected model makes its predictions.

The main objectives are:
```
1. Prepare and preprocess the chest X-ray dataset.

2. Train and evaluate three pretrained CNN models.

3. Compare model performance using classification metrics, particularly the F1-score.

4. Apply Grad-CAM and LIME to explain model predictions.

5. Examine correct and incorrect predictions to assess the reliability of the explanations.
```
## 2. Dataset

Dataset: Chest X-Ray Images (Pneumonia)

Source: [Kaggle – Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

The dataset contains chest X-ray images belonging to two classes:
```
NORMAL

PNEUMONIA
```
The original training dataset was cleaned by removing exact duplicate images. The cleaned training data was then divided into training and validation sets using an 80:20 stratified split.

The original test dataset was retained for final model evaluation.

Final Dataset Distribution
|Dataset|NORMAL|PNEUMONIA|Total|
| --- | --- | --- | --- |
|Training|1,072|3,080|4,152|
|Validation|268|770|1,038|
|Testing|231|387|618|
|Total|1571|4,237|5,808|

Exact duplicate checking was performed to reduce the risk of duplicate-image leakage between dataset splits.

Note: The dataset is not included in this GitHub repository. Download it from Kaggle and place it in the expected directory before running the notebook.

## 3. Models Implemented

Three pretrained CNN models were used for comparison:

|Model|Architecture|Parameters|
|---|---|---|
|VGG16|VGG-based CNN|134,268,738|
|ResNet18|Residual CNN|11,177,538|
|MobileNetV2|Lightweight CNN|2,226,434|

All three models were pretrained on ImageNet and fine-tuned for binary pneumonia classification.

### Model Selection

MobileNetV2 was selected for the XAI experiments based on its strong validation F1-score and considerably smaller model size.


