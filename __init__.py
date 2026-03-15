"""
Bird Sound Classification - Ensemble Deep Learning System

A production-ready machine learning system for classifying bird vocalizations
using an ensemble of three expert neural networks.

Phases:
1. Data Engineering & Pre-processing
   - Audio standardization (32kHz mono)
   - Bandpass filtering (20Hz - 16kHz)
   - Mel-spectrogram transformation (128 mels)
   - Heavy data augmentation (noise, masking, mixing)

2. Model Architectures
   - Spatial Expert: EfficientNet-B0 (5.3M params)
   - Temporal Expert: Vision Transformer (84M params)
   - Event Locator: CRNN (2.5M params)

3. 5-Fold Cross-Validation
   - Train 5 versions of each model
   - Robustness against overfitting
   - Ensemble diversity

4. Weighted Rank Average Ensemble
   - Convert scores to ranks
   - Apply expert weights (30%, 35%, 35%)
   - More robust than simple averaging

Quick Start:
    1. pip install -r requirements.txt
    2. python test_pipeline.py  # Verify installation
    3. python train.py          # Train all models
    4. python inference_main.py # Generate predictions

Documentation:
    - README.md: Comprehensive documentation
    - QUICKSTART.md: 5-minute quick start
    - ARCHITECTURE.md: System design & diagrams
    - PROJECT_SUMMARY.md: Project overview
    - FILE_MANIFEST.md: Complete file listing

Author: Bird Sound Classification Contributors
License: MIT
Year: 2024
"""

__version__ = "1.0.0"
__author__ = "Bird Sound Classification Contributors"

from config.config import CONFIG, ProjectConfig

__all__ = [
    "CONFIG",
    "ProjectConfig",
]
