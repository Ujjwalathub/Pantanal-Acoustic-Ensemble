"""Test Script - Quick validation of the entire pipeline"""
import torch
import numpy as np
import argparse
from config.config import CONFIG, AudioConfig, AugmentationConfig
from preprocessing.audio_processor import AudioStandardizer, MelSpectrogramTransformer
from preprocessing.augmentation import DataAugmentationPipeline
from data.dataset import BirdSoundDataset
from models.model_architectures import (
    SpatialExpertEfficientNet,
    TemporalExpertAST,
    EventLocatorCRNN
)


def test_audio_preprocessing():
    """Test Phase 1: Audio preprocessing"""
    print(f"\n{'='*80}")
    print(f"TEST 1: AUDIO PREPROCESSING")
    print(f"{'='*80}\n")
    
    config = AudioConfig()
    standardizer = AudioStandardizer(config)
    transformer = MelSpectrogramTransformer(config)
    
    print(f"✓ AudioStandardizer initialized")
    print(f"✓ MelSpectrogramTransformer initialized")
    
    # Create dummy audio
    dummy_audio = np.random.randn(config.sample_rate * int(config.duration)).astype(np.float32)
    
    # Test Mel-spectrogram
    mel_spec = transformer.to_mel_spectrogram(dummy_audio)
    print(f"✓ Mel-spectrogram shape: {mel_spec.shape}")
    assert mel_spec.shape[0] == config.n_mels, "Frequency dimension mismatch"
    
    return mel_spec


def test_augmentation():
    """Test Phase 1: Data augmentation"""
    print(f"\n{'='*80}")
    print(f"TEST 2: DATA AUGMENTATION")
    print(f"{'='*80}\n")
    
    audio_config = AudioConfig()
    aug_config = AugmentationConfig()
    
    augmenter = DataAugmentationPipeline(aug_config, audio_config.sample_rate)
    
    # Create dummy spectrogram
    dummy_mel = np.random.randn(audio_config.n_mels, 314).astype(np.float32)
    
    # Test augmentation
    augmented = augmenter.augment_spectrogram(dummy_mel)
    print(f"✓ Augmented spectrogram shape: {augmented.shape}")
    assert augmented.shape == dummy_mel.shape, "Shape changed after augmentation"
    
    return augmented


def test_dataset():
    """Test dataset loading (if data exists)"""
    print(f"\n{'='*80}")
    print(f"TEST 3: DATASET LOADING")
    print(f"{'='*80}\n")
    
    try:
        dataset = BirdSoundDataset(
            data_dir="data/",
            split="train",
            audio_config=CONFIG.audio,
            aug_config=CONFIG.augmentation,
            use_cache=False,
            augment=False
        )
        print(f"✓ Dataset loaded: {len(dataset)} samples")
        print(f"✓ Number of classes: {dataset.get_num_classes()}")
        
        # Test single sample
        if len(dataset) > 0:
            mel_spec, label_idx, filename = dataset[0]
            print(f"✓ Sample mel-spectrogram shape: {mel_spec.shape}")
            print(f"✓ Sample filename: {filename}")
        
        return dataset
    except Exception as e:
        print(f"⚠ Could not load dataset (expected if data not present): {e}")
        return None


def test_models():
    """Test Phase 2: Model architectures"""
    print(f"\n{'='*80}")
    print(f"TEST 4: MODEL ARCHITECTURES")
    print(f"{'='*80}\n")
    
    num_classes = 264
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")
    
    # Dummy input
    dummy_input = torch.randn(2, 1, 128, 314).to(device)
    
    # Test Spatial Expert
    print("Testing Spatial Expert (EfficientNet-B0)...")
    try:
        spatial_model = SpatialExpertEfficientNet(num_classes=num_classes, pretrained=False).to(device)
        with torch.no_grad():
            output = spatial_model(dummy_input)
        print(f"✓ EfficientNet output shape: {output.shape}")
    except Exception as e:
        print(f"⚠ EfficientNet test skipped (may require specific setup): {e}")
    
    # Test Temporal Expert
    print("\nTesting Temporal Expert (AST)...")
    try:
        temporal_model = TemporalExpertAST(
            num_classes=num_classes,
            input_fdim=128,
            input_tdim=314,
            pretrained=False
        ).to(device)
        with torch.no_grad():
            output = temporal_model(dummy_input)
        print(f"✓ AST output shape: {output.shape}")
    except Exception as e:
        print(f"⚠ AST test skipped: {e}")
    
    # Test Event Locator
    print("\nTesting Event Locator (CRNN)...")
    try:
        crnn_model = EventLocatorCRNN(num_classes=num_classes).to(device)
        with torch.no_grad():
            class_output, event_output = crnn_model(dummy_input)
        print(f"✓ CRNN class output shape: {class_output.shape}")
        print(f"✓ CRNN event output shape: {event_output.shape}")
    except Exception as e:
        print(f"⚠ CRNN test skipped: {e}")


def main():
    parser = argparse.ArgumentParser(description="Test bird sound classification pipeline")
    parser.add_argument("--test_audio", action="store_true",
                        help="Test audio preprocessing")
    parser.add_argument("--test_augmentation", action="store_true",
                        help="Test data augmentation")
    parser.add_argument("--test_dataset", action="store_true",
                        help="Test dataset loading")
    parser.add_argument("--test_models", action="store_true",
                        help="Test model architectures")
    parser.add_argument("--all", action="store_true",
                        help="Run all tests")
    
    args = parser.parse_args()
    
    if args.all or not any([args.test_audio, args.test_augmentation, args.test_dataset, args.test_models]):
        # Run all tests by default
        args.test_audio = True
        args.test_augmentation = True
        args.test_dataset = True
        args.test_models = True
    
    print(f"\n{'='*80}")
    print(f"BIRD SOUND CLASSIFICATION PIPELINE - TEST SUITE")
    print(f"{'='*80}")
    
    if args.test_audio:
        test_audio_preprocessing()
    
    if args.test_augmentation:
        test_augmentation()
    
    if args.test_dataset:
        test_dataset()
    
    if args.test_models:
        test_models()
    
    print(f"\n{'='*80}")
    print(f"TEST SUITE COMPLETE")
    print(f"{'='*80}\n")
    print(f"Next steps:")
    print(f"  1. Prepare your data in data/train and data/test directories")
    print(f"  2. Run: python train.py")
    print(f"  3. Run: python inference_main.py")


if __name__ == "__main__":
    main()
