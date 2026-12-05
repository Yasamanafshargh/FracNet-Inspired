# FracNet-Inspired: Bone Fracture Detection Using Deep Learning

An academic project inspired by the paper:

**FracNet: An end-to-end deep learning framework for bone fracture detection (2025)**

## Overview

This project aims to develop a machine learning pipeline for detecting bone fractures in X-ray images.

The implementation is inspired by the FracNet research framework, focusing on CNN-based feature extraction and machine learning classification.

## Dataset

The project uses the FracAtlas dataset.

Initial dataset statistics:

- Total images: 4,083
- Non-fractured images: 3,364
- Fractured images: 719

The dataset is divided into three subsets:

- Training: 70%
- Validation: 15%
- Testing: 15%

Dataset images are not included in this repository.

## Methodology

The planned pipeline consists of:

1. Dataset inspection and preparation
2. Image preprocessing
3. CNN-based feature extraction using MobileNetV2
4. Feature selection and dimensionality reduction
5. Machine learning classification
6. Majority voting
7. Model evaluation and comparison

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Project Status

Currently, the dataset inspection and preparation stages have been completed.

MobileNetV2 feature extraction is the next implementation stage.

## Disclaimer

This is an academic research project and is not intended for clinical diagnosis.

## Reference

FracNet: An end-to-end deep learning framework for bone fracture detection. Pattern Recognition Letters, 190 (2025), 1–7.

DOI: https://doi.org/10.1016/j.patrec.2025.01.034