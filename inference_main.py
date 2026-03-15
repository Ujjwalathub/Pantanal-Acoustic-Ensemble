"""Main Inference Script - Generate predictions for test set"""
import torch
import argparse
import os
from pathlib import Path
from config.config import CONFIG, AudioConfig, AugmentationConfig
from data.dataset import BirdSoundDataset
from inference.ensemble import EnsembleInference, EnsembleSubmissionGenerator
from training.trainer import KFoldTrainer


def find_checkpoint_files(checkpoint_dir: str, model_name: str, num_folds: int = 5):
    """Find checkpoint files for a given model"""
    checkpoints = []
    for fold_idx in range(num_folds):
        checkpoint_path = os.path.join(
            checkpoint_dir,
            f"{model_name}_fold{fold_idx}_best.pt"
        )
        if os.path.exists(checkpoint_path):
            checkpoints.append(checkpoint_path)
        else:
            print(f"Warning: Checkpoint not found: {checkpoint_path}")
    
    return checkpoints


def main():
    parser = argparse.ArgumentParser(description="Run inference with ensemble model")
    parser.add_argument("--data_dir", type=str, default="data/",
                        help="Path to data directory")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/",
                        help="Directory with model checkpoints")
    parser.add_argument("--output_dir", type=str, default="outputs/",
                        help="Output directory for submission CSV")
    parser.add_argument("--submission_name", type=str, default="submission.csv",
                        help="Name of submission file")
    parser.add_argument("--cache_dir", type=str, default="cache/",
                        help="Directory for cached features")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for inference")
    parser.add_argument("--ensemble_method", type=str, default="weighted_rank_average",
                        choices=["weighted_rank_average", "weighted_average", "voting"],
                        help="Ensemble aggregation method")
    parser.add_argument("--num_folds", type=int, default=5,
                        help="Number of folds")
    parser.add_argument("--num_classes", type=int, default=264,
                        help="Number of bird species classes")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"BIRD SOUND CLASSIFICATION - INFERENCE")
    print(f"{'='*80}\n")
    print(f"Config Summary:")
    print(f"  Data Dir: {args.data_dir}")
    print(f"  Checkpoint Dir: {args.checkpoint_dir}")
    print(f"  Output Dir: {args.output_dir}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Ensemble Method: {args.ensemble_method}")
    print(f"  Num Folds: {args.num_folds}")
    print(f"  Num Classes: {args.num_classes}")
    print()
    
    # Load training dataset to get label mapping
    print("Loading training dataset for label mapping...")
    train_dataset = BirdSoundDataset(
        data_dir=args.data_dir,
        split="train",
        audio_config=CONFIG.audio,
        aug_config=CONFIG.augmentation,
        use_cache=True,
        cache_dir=args.cache_dir,
        augment=False  # No augmentation for inference
    )
    print(f"✓ Loaded {len(train_dataset)} training samples")
    
    # Load test dataset
    print("\nLoading test dataset...")
    test_dataset = BirdSoundDataset(
        data_dir=args.data_dir,
        split="test",
        audio_config=CONFIG.audio,
        aug_config=CONFIG.augmentation,
        use_cache=True,
        cache_dir=args.cache_dir,
        augment=False
    )
    print(f"✓ Loaded {len(test_dataset)} test samples")
    
    # Find checkpoints
    print(f"\nLocating model checkpoints...")
    spatial_checkpoints = find_checkpoint_files(
        args.checkpoint_dir, "spatial_expert", args.num_folds
    )
    temporal_checkpoints = find_checkpoint_files(
        args.checkpoint_dir, "temporal_expert", args.num_folds
    )
    crnn_checkpoints = find_checkpoint_files(
        args.checkpoint_dir, "crnn_expert", args.num_folds
    )
    
    print(f"✓ Found {len(spatial_checkpoints)} spatial expert checkpoints")
    print(f"✓ Found {len(temporal_checkpoints)} temporal expert checkpoints")
    print(f"✓ Found {len(crnn_checkpoints)} CRNN checkpoints")
    
    if not (spatial_checkpoints and temporal_checkpoints and crnn_checkpoints):
        raise ValueError("Not all checkpoints found. Please train the models first.")
    
    # Initialize ensemble
    print(f"\nInitializing ensemble inference...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    ensemble = EnsembleInference(
        ensemble_config=CONFIG.ensemble,
        num_classes=args.num_classes,
        device=device
    )
    
    # Load models
    print(f"\nLoading model checkpoints...")
    ensemble.load_fold_models(
        spatial_checkpoints=spatial_checkpoints,
        temporal_checkpoints=temporal_checkpoints,
        crnn_checkpoints=crnn_checkpoints
    )
    print(f"✓ Loaded all ensemble models")
    
    # Generate predictions
    print(f"\nGenerating predictions on test set...")
    submission_generator = EnsembleSubmissionGenerator(
        ensemble_inference=ensemble,
        dataset=train_dataset,
        output_path=os.path.join(args.output_dir, args.submission_name)
    )
    
    submission_df = submission_generator.generate_predictions(
        test_dataset=test_dataset,
        batch_size=args.batch_size,
        method=args.ensemble_method
    )
    
    # Save submission
    output_path = os.path.join(args.output_dir, args.submission_name)
    submission_generator.save_submission(submission_df, output_path)
    
    print(f"\n{'='*80}")
    print(f"INFERENCE COMPLETE!")
    print(f"{'='*80}\n")
    print(f"Submission saved to: {output_path}")
    print(f"Shape: {submission_df.shape}")
    print(f"First few rows:\n{submission_df.head()}")


if __name__ == "__main__":
    main()
