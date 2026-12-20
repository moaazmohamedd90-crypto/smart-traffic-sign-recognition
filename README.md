# Smart Traffic Sign Recognition 🚦

A Deep Learning project for classifying German traffic signs using the **GTSRB dataset** and comparing three models: Basic CNN, DF-CNN, and EfficientNet-B0.

## Project Overview

- 43 traffic sign classes.
- Image classification using TensorFlow and Keras.
- Data preprocessing and model training.
- Group-level data leakage investigation and correction.
- Performance evaluation and model comparison.

## Dataset

**GTSRB – German Traffic Sign Recognition Benchmark**

- Training images: 39,209
- Official test images: 12,630
- Classes: 43
- Original image size: 30 × 30 × 3

[Dataset Source – Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)

*Dataset files are not included in this repository.*

## Data Leakage Prevention

An initial audit identified shared acquisition groups between training and validation data.

To address this issue, we used `StratifiedGroupKFold` to create a group-aware split.

| Split | Images |
|---|---:|
| Training | 31,379 |
| Validation | 7,830 |
| Official Test | 12,630 |

**Leakage audit:** 0 shared groups and 0 shared image paths between training and validation.

One group-aware split was selected; full five-fold cross-validation was not performed.

## Models

| Model | Description |
|---|---|
| Basic CNN | Baseline convolutional network |
| DF-CNN | Paper-inspired convolutional architecture |
| EfficientNet-B0 | ImageNet transfer learning |

*DF-CNN is an inspired implementation, not an exact reproduction of the research paper.*

## Final Results

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| Basic CNN | 94.13% | 91.45% |
| **DF-CNN** | **95.54%** | **92.80%** |
| EfficientNet-B0 | 86.78% | 80.09% |

DF-CNN achieved the best test accuracy and Macro F1 among the evaluated models.

## Results Visualization

![Accuracy Comparison](results/final_comparison/01_accuracy_comparison.png)

![Precision Recall F1](results/final_comparison/02_precision_recall_f1.png)

![Model Parameters](results/final_comparison/05_parameters.png)

## Project Structure

```text
Smart_Traffic_Sign_Recognition/
├── README.md
├── .gitignore
├── dataset_exploration.py
├── 02_preprocessing.py
├── 03_basic_cnn.py
├── 04_df_cnn_original.py
├── 05_evaluation_audit.py
├── 06_group_aware_split.py
├── 07_df_cnn_group_aware
