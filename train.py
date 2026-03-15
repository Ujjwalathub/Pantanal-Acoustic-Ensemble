"""Main Training Script - Orchestrates all 4 phases"""
import torch
import argparse
import os
import sys

# Add the script directory to Python path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from config.config import CONFIG, AudioConfig, AugmentationConfig, TrainingConfig
from data.dataset import BirdSoundDataset
from training.trainer import KFoldTrainer
from models.model_architectures import (
    SpatialExpertEfficientNet,
    TemporalExpertAST,
    EventLocatorCRNN
)


def main():
    # Change to script directory to ensure relative paths work
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # GPU Configuration
    print(f"\n{'='*80}")
    print(f"GPU CONFIGURATION")
    print(f"{'='*80}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("[WARNING] CUDA not available. Training will be slow on CPU.")
    
    # Enable Tensor Cores on RTX 30-series GPUs for faster training
    # 'high' = best performance (RTX 3050 recommended)
    # 'medium' = balanced performance (default)
    # 'highest' = maximum accuracy (slower)
    torch.set_float32_matmul_precision('high')
    
    # Enable GPU synchronization for better memory management
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    parser = argparse.ArgumentParser(description="Train bird sound classification ensemble")
    parser.add_argument("--data_dir", type=str, default="data/",
                        help="Path to data directory")
    parser.add_argument("--exp_name", type=str, default="bird_sound_ensemble",
                        help="Experiment name for logging")
    parser.add_argument("--num_epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--num_folds", type=int, default=5,
                        help="Number of folds for cross-validation")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/",
                        help="Directory to save checkpoints")
    parser.add_argument("--cache_dir", type=str, default="cache/",
                        help="Directory for cached features")
    parser.add_argument("--use_cache", action="store_true", default=True,
                        help="Use cached features")
    parser.add_argument("--models", type=str, default="all",
                        choices=["all", "spatial", "temporal", "crnn"],
                        help="Which models to train")
    parser.add_argument("--device_id", type=int, default=0,
                        help="GPU device ID to use (0 for first GPU, etc.)")
    parser.add_argument("--mixed_precision", action="store_true", default=True,
                        help="Use mixed precision training on GPU")
    args = parser.parse_args()
    
    # Update config
    CONFIG.training.num_epochs = args.num_epochs
    CONFIG.training.batch_size = args.batch_size
    CONFIG.training.learning_rate = args.learning_rate
    CONFIG.training.num_folds = args.num_folds
    CONFIG.data_dir = args.data_dir
    CONFIG.model_checkpoint_dir = args.checkpoint_dir
    
    print(f"\n{'='*80}")
    print(f"BIRD SOUND CLASSIFICATION ENSEMBLE - TRAINING")
    print(f"{'='*80}\n")
    print(f"Config Summary:")
    print(f"  Data Dir: {CONFIG.data_dir}")
    print(f"  Batch Size: {CONFIG.training.batch_size}")
    print(f"  Learning Rate: {CONFIG.training.learning_rate}")
    print(f"  Num Epochs: {CONFIG.training.num_epochs}")
    print(f"  Num Folds: {CONFIG.training.num_folds}")
    print(f"  Checkpoint Dir: {CONFIG.model_checkpoint_dir}")
    print()
    
    # Phase 1: Load and preprocess data
    print(f"\n{'='*80}")
    print(f"PHASE 1: DATA PREPROCESSING")
    print(f"{'='*80}\n")
    
    print("Loading training dataset...")
    train_dataset = BirdSoundDataset(
        data_dir=CONFIG.data_dir,
        split="train",
        audio_config=CONFIG.audio,
        aug_config=CONFIG.augmentation,
        use_cache=args.use_cache,
        cache_dir=args.cache_dir,
        augment=True  # Enable augmentation for training
    )
    
    num_classes = train_dataset.get_num_classes()
    print(f"[OK] Loaded {len(train_dataset)} training samples")
    print(f"[OK] Number of classes: {num_classes}")
    
    # Update model config with actual number of classes
    CONFIG.model.efficientnet_num_classes = num_classes
    CONFIG.model.crnn_num_classes = num_classes
    CONFIG.model.ast_input_tdim = CONFIG.audio.sample_rate * CONFIG.audio.duration // CONFIG.audio.hop_length
    
    # Phase 2-4: Initialize trainer
    print(f"\n{'='*80}")
    print(f"PHASE 2-4: MODEL TRAINING & ENSEMBLE")
    print(f"{'='*80}\n")
    
    trainer = KFoldTrainer(
        dataset=train_dataset,
        config=CONFIG.training,
        num_folds=args.num_folds,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # Train spatial expert (EfficientNet-B0)
    if args.models in ["all", "spatial"]:
        print("\n>>> Training Spatial Expert (EfficientNet-B0)...")
        spatial_results = trainer.train_all_folds(
            lambda: SpatialExpertEfficientNet(
                num_classes=num_classes,
                pretrained=True
            ),
            model_name="spatial_expert"
        )
        print(f"[OK] Trained {len(spatial_results)} folds for Spatial Expert")
        print(f"  Results: {spatial_results}")
    
    # Train temporal expert (AST)
    if args.models in ["all", "temporal"]:
        print("\n>>> Training Temporal Expert (Audio Spectrogram Transformer)...")
        temporal_results = trainer.train_all_folds(
            lambda: TemporalExpertAST(
                num_classes=num_classes,
                input_fdim=CONFIG.audio.n_mels,
                input_tdim=CONFIG.model.ast_input_tdim,
                pretrained=True
            ),
            model_name="temporal_expert"
        )
        print(f"[OK] Trained {len(temporal_results)} folds for Temporal Expert")
        print(f"  Results: {temporal_results}")
    
    # Train event locator (CRNN)
    if args.models in ["all", "crnn"]:
        print("\n>>> Training Event Locator (CRNN)...")
        crnn_results = trainer.train_all_folds(
            lambda: EventLocatorCRNN(num_classes=num_classes),
            model_name="crnn_expert"
        )
        print(f"[OK] Trained {len(crnn_results)} folds for Event Locator")
        print(f"  Results: {crnn_results}")
    
    print(f"\n{'='*80}")
    print(f"TRAINING COMPLETE!")
    print(f"{'='*80}\n")
    print(f"Checkpoints saved to: {args.checkpoint_dir}")
    print(f"Next step: Run inference script to generate predictions on test set")


if __name__ == "__main__":
    main()
