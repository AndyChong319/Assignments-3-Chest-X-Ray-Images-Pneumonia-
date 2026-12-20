# WQF7009 Assignments-3-Chest-X-Ray-Images-Pneumonia-
## 1. Project Overview

This project implements a chest X-ray classification system using three pretrained convolutional neural network (CNN) models: VGG16, ResNet18 and MobileNetV2.

The models classify chest X-ray images into two categories:
```
  1. NORMAL – Chest X-ray images without pneumonia.

  2. PNEUMONIA – Chest X-ray images showing pneumonia.
```
In addition to classification, this project applies two Explainable AI (XAI) methods to understand the image regions influencing the model's predictions:

- Gradient-weighted Class Activation Mapping (Grad-CAM)

- Local Interpretable Model-agnostic Explanations (LIME)

The purpose is to compare the classification performance of different CNN architectures and examine how explainability methods can help interpret their predictions.

Important: This project is for academic and educational purposes only. It is not a clinically validated diagnostic system and should not be used for medical diagnosis.

## 2. Dataset

The dataset used in this project is the Chest X-Ray Images (Pneumonia) dataset by Paul Mooney.

Original source:[Kaggle – Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

After downloading, extract the dataset into the following directory structure:
```
chest_xray/
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    │
    ├── val/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    │
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```
The notebook performs duplicate checking and creates the training and validation split used in this project.

The Final Dataset Distribution will be:
|Dataset|NORMAL|PNEUMONIA|Total|
| --- | --- | --- | --- |
|**Training**|1,072|3,080|4,152|
|**Validation**|268|770|1,038|
|**Testing**|231|387|618|
|**Total**|1,571|4,237|5,808|

## 3. Models Implemented

Three pretrained CNN models were fine-tuned and evaluated:

- VGG16

- ResNet18

- MobileNetV2

The trained model checkpoints are provided below:

Google Drive – Trained Model Checkpoints:

VGG16: [Download VGG16 Checkpoint](https://drive.google.com/file/d/1I2YgN4Boclpe2GISeZ_7PdoQBftSCzMJ/view?usp=sharing)

ResNet18: [Download ResNet18 Checkpoint](https://drive.google.com/file/d/1LOt_PWphDud-eZvrgkf0GME64t3o-3ea/view?usp=sharing)

The downloaded files should retain the following filenames:
```
vgg16_best.pth
resnet18_best.pth
```
Place both files inside the models/ directory:
```
models/
├── vgg16_best.pth
├── resnet18_best.pth
└── mobilenetv2_best.pth
```
The MobileNetV2 checkpoint is included directly in this repository.

The notebook loads the saved checkpoints for model evaluation and XAI visualisation. Therefore, it is not necessary to retrain the models if all required checkpoints have been downloaded and placed in the correct directory.

Note: If you wish to train the models again, you can run the training cells in the notebook to generate new checkpoints.

## 4. How to Run the Project

### Step 1: Download the dataset

Download and extract the dataset from the Kaggle link provided in Section 2.

Ensure that the dataset is placed under:
```
chest_xray/chest_xray/
```
### Step 2: Install the required libraries

Install the required Python libraries:
```
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn lime scikit-image pillow
```

### Step 3: Run the notebook

Open the the notebook [Assignment 3_Chong Yao Liang_24231827](https://github.com/AndyChong319/Assignments-3-Chest-X-Ray-Images-Pneumonia-/blob/main/Assignment%203_Chong%20Yao%20Liang_24231827.ipynb), run the notebook cells in order to perform the following tasks:

* Dataset loading and preprocessing.

* Duplicate checking and data splitting.

* Training and validation of the three CNN models.

* Model evaluation and comparison.

* Grad-CAM implementation and visualisation.

* LIME implementation and visualisation.

Note: A CUDA-compatible GPU is recommended for faster model training and XAI experiments.

The following notebook cells identify the main implementation stages:
|Operation|	Notebook cell|
|---|---|
|Library imports and random seed configuration|	Cell 1|
|Dataset loading|	Cell 3|
|Input and target separation|	Cell 7|
|Duplicate inspection|	Cell 10|
|Initial duplicate-aware split attempt|	Cell 11|
|Preprocessing definitions|	Cell 12|
|Duplicate removal|	Cell 13|
|Final training-validation split and subset creation|	Cell 14|
|Data leakage verification|	Cell 15|
|Final class distribution and tensor inspection|	Cell 16|
|Model and training configuration|	Cells 18–23|
|Model training|	Cell 25|
|Test evaluation|	Cell 27|
|Loading the selected MobileNetV2 checkpoint|	Cell 30|
|Selection of four XAI test cases|	Cell 31|
|Grad-CAM implementation|	Cell 32|
|LIME implementation and visualisation|	Cells 34–35|

## 5. Model Evaluation Results

The three models were evaluated using the held-out test dataset containing 618 images.

The classification results are:
| Model | Accuracy | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| **VGG16** | 74.60% | 0.7114 | 1.0000 | 0.8314 |
| **ResNet18** | 79.61% | 0.7554 | 0.9974 | 0.8597 |
| **MobileNetV2** | 85.92% | 0.8178 | 0.9974 | 0.8987 |

MobileNetV2 achieved the highest test accuracy and F1-score among the three models. Therefore, it was selected for the subsequent explainability experiments.

## 6. Sample Results

The project applies Grad-CAM and LIME to four representative test cases:
```
1. True Negative (TN)
2. True Positive (TP)
3. False Positive (FP)
4. False Negative (FN)
```
These cases demonstrate how the two XAI methods explain both correct and incorrect model predictions.
<img width="5617" height="5760" alt="all_cases_gradcam_comparison" src="https://github.com/user-attachments/assets/fe1bd06a-467a-42b9-b6a8-0321b522ec2d" />
<img width="4222" height="5760" alt="all_cases_lime_comparison" src="https://github.com/user-attachments/assets/cd644634-c926-4a88-83c7-89b83bd66c7a" />
