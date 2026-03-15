# Pantanal Bioacoustic Ensemble 🐾🎧

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/-PyTorch%20Lightning-792ee5)](https://www.pytorchlightning.ai/)

## Overview
This project was developed for the **2026 Pantanal Bioacoustic Challenge**. The goal is to automate biodiversity monitoring in the Brazilian Pantanal—one of the world's most diverse but threatened ecosystems—by identifying animal species from messy, field-collected audio data.

Our solution uses a **Multi-Expert Ensemble** approach, combining spatial, temporal, and event-based deep learning architectures to achieve high ROC-AUC scores across 234 species (birds, mammals, amphibians, and more).

---

## 🚀 Key Features
* **Multi-Expert Architecture**:
    * **Spatial Expert (EfficientNet-B0)**: Captures visual patterns in Mel-spectrograms.
    * **Temporal Expert (Vision Transformer - AST)**: Models long-range rhythms and sequences.
    * **Event Locator (CRNN)**: Pinpoints specific sound events to reduce false positives.
* **Production-Ready Pipeline**: 5-fold cross-validation, automated caching for 10x faster iteration, and 16-bit Mixed Precision (AMP) for GPU optimization.
* **Robust Preprocessing**: Custom bandpass filtering (50Hz - 15,000Hz) and heavy SpecAugment for noise resilience.

---

## 📁 Project Structure
```text
├── config/             # Centralized hyperparameter management
├── data/               # Dataset classes and split logic
├── models/             # Expert model architectures (CNN, ViT, CRNN)
├── preprocessing/      # Audio standardization and Mel-spectrogram transforms
├── training/           # PyTorch Lightning trainer and fold logic
├── train.py            # Main entry point for training
├── inference.py        # Ensemble prediction and submission generation
└── requirements.txt    # Project dependencies
