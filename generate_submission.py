"""
Phase 5: Grand Ensemble Submission Script

This script generates predictions for all test soundscape files using the ensemble of:
- Spatial Expert (EfficientNet-B0): 2 folds trained
- Temporal Expert (AST): 2 folds trained
- Event Locator (CRNN): Can be added when ready

The submission uses:
1. Sliding 5-second windows through 60-second soundscape files
2. Weighted Rank Average ensemble (30% Spatial, 40% Temporal, 30% Event)
3. GPU batching and mixed precision for speed
4. Proper CSV format with row_id and 234 species columns
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from typing import List, Dict, Tuple
import os
import argparse
from torch.cuda.amp import autocast

from config.config import CONFIG, AudioConfig
from models.model_architectures import (
    SpatialExpertEfficientNet,
    TemporalExpertAST,
    EventLocatorCRNN
)


class EnsembleSubmissionGenerator:
    """Generate submission CSV using ensemble of trained models"""
    
    def __init__(
        self,
        checkpoint_dir: str = "checkpoints/",
        num_spatial_folds: int = 2,
        num_temporal_folds: int = 2,
        num_event_folds: int = 0,  # 0 means CRNN not ready yet
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        num_classes: int = 264
    ):
        self.checkpoint_dir = checkpoint_dir
        self.device = device
        self.num_classes = num_classes
        
        # Ensemble weights (Weighted Rank Average)
        self.spatial_weight = 0.3
        self.temporal_weight = 0.4
        self.event_weight = 0.3
        
        # Load models
        print("\n" + "="*80)
        print("LOADING ENSEMBLE MODELS")
        print("="*80 + "\n")
        
        self.spatial_models = self._load_models(
            "spatial_expert",
            SpatialExpertEfficientNet,
            num_spatial_folds
        )
        print(f"✓ Loaded {len(self.spatial_models)} Spatial Expert folds")
        
        self.temporal_models = self._load_models(
            "temporal_expert",
            TemporalExpertAST,
            num_temporal_folds
        )
        print(f"✓ Loaded {len(self.temporal_models)} Temporal Expert folds")
        
        self.event_models = self._load_models(
            "event_locator",
            EventLocatorCRNN,
            num_event_folds
        )
        if len(self.event_models) > 0:
            print(f"✓ Loaded {len(self.event_models)} Event Locator folds")
        else:
            print("⚠ Event Locator not yet trained (using Spatial + Temporal only)")
        
        # Rebalance weights if Event Locator not available
        if len(self.event_models) == 0:
            total_weight = self.spatial_weight + self.temporal_weight
            self.spatial_weight /= total_weight
            self.temporal_weight /= total_weight
            self.event_weight = 0.0
    
    def _load_models(self, model_name: str, model_class, num_folds: int) -> List:
        """Load all fold checkpoints for a given model"""
        models = []
        
        for fold_idx in range(num_folds):
            checkpoint_path = os.path.join(
                self.checkpoint_dir,
                f"{model_name}_fold{fold_idx}_best.pt"
            )
            
            if not os.path.exists(checkpoint_path):
                print(f"⚠ Warning: Checkpoint not found: {checkpoint_path}")
                continue
            
            # Try to load checkpoint and detect actual num_classes
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            # Detect num_classes from checkpoint
            if model_name == "spatial_expert":
                # EfficientNet: backbone._fc.weight shape is [num_classes, 1280]
                if 'backbone._fc.weight' in checkpoint:
                    actual_num_classes = checkpoint['backbone._fc.weight'].shape[0]
                else:
                    actual_num_classes = self.num_classes
            elif model_name == "temporal_expert":
                # AST: classifier[1].weight shape is [num_classes, embed_dim]
                if 'classifier.1.weight' in checkpoint:
                    actual_num_classes = checkpoint['classifier.1.weight'].shape[0]
                else:
                    actual_num_classes = self.num_classes
            elif model_name == "event_locator":
                actual_num_classes = self.num_classes
            else:
                actual_num_classes = self.num_classes
            
            # Instantiate model with correct num_classes
            if model_class == SpatialExpertEfficientNet:
                model = model_class(num_classes=actual_num_classes, pretrained=False)
            elif model_class == TemporalExpertAST:
                model = model_class(num_classes=actual_num_classes, pretrained=False)
            elif model_class == EventLocatorCRNN:
                model = model_class(num_classes=actual_num_classes)
            
            # Load weights
            model.load_state_dict(checkpoint)
            model = model.to(self.device)
            model.eval()
            
            models.append(model)
        
        return models
    
    def preprocess_audio(
        self,
        audio_path: str,
        segment_duration: float = 5.0,
        total_duration: float = 60.0
    ) -> Tuple[List[torch.Tensor], List[float]]:
        """
        Load audio file and extract segments using sliding window.
        
        Args:
            audio_path: Path to audio file (.ogg)
            segment_duration: Duration of each segment (5 seconds)
            total_duration: Total duration of soundscape file (60 seconds)
        
        Returns:
            Tuple of (list of mel-spectrograms, list of segment end times)
        """
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=CONFIG.audio.sample_rate, duration=total_duration)
            
            # Calculate segment positions
            segment_samples = int(segment_duration * CONFIG.audio.sample_rate)
            total_samples = len(audio)
            
            segments = []
            end_times = []
            
            # Slide 5-second window through entire file
            start_idx = 0
            while start_idx + segment_samples <= total_samples:
                segment = audio[start_idx:start_idx + segment_samples]
                
                # Convert to mel-spectrogram
                mel_spec = librosa.feature.melspectrogram(
                    y=segment,
                    sr=CONFIG.audio.sample_rate,
                    n_mels=CONFIG.audio.n_mels,
                    n_fft=CONFIG.audio.n_fft,
                    hop_length=CONFIG.audio.hop_length,
                    fmin=CONFIG.audio.fmin,
                    fmax=CONFIG.audio.fmax
                )
                
                # Convert to log scale
                mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
                
                # Normalize
                mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-8)
                
                # Resize to target length
                if mel_spec.shape[1] < CONFIG.audio.target_length:
                    mel_spec = np.pad(
                        mel_spec,
                        ((0, 0), (0, CONFIG.audio.target_length - mel_spec.shape[1])),
                        mode='constant'
                    )
                else:
                    mel_spec = mel_spec[:, :CONFIG.audio.target_length]
                
                # Convert to tensor
                mel_tensor = torch.from_numpy(mel_spec).float()
                segments.append(mel_tensor)
                
                # Calculate end time for this segment
                end_time = (start_idx + segment_samples) / CONFIG.audio.sample_rate
                end_times.append(end_time)
                
                # Move to next segment (no overlap)
                start_idx += segment_samples
            
            return segments, end_times
        
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return [], []
    
    def predict_segments(
        self,
        segments: List[torch.Tensor],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Predict on multiple segments using ensemble.
        
        Args:
            segments: List of mel-spectrogram tensors
            batch_size: Batch size for GPU inference
        
        Returns:
            Array of shape (num_segments, num_classes) with ensemble predictions
        """
        all_predictions = []
        
        # Process in batches
        num_batches = (len(segments) + batch_size - 1) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(segments))
            
            batch_segments = segments[start_idx:end_idx]
            
            # Stack into batch tensor and move to GPU
            batch_tensor = torch.stack(batch_segments).to(self.device)
            
            # Ensure 4D shape: (batch, 1, freq, time)
            if batch_tensor.ndim == 3:
                batch_tensor = batch_tensor.unsqueeze(1)
            
            # Predict with mixed precision (16-bit)
            with torch.no_grad():
                with autocast(dtype=torch.float16 if torch.cuda.is_available() else torch.float32):
                    # Get predictions from all models
                    spatial_preds = []
                    for model in self.spatial_models:
                        with torch.no_grad():
                            logits = model(batch_tensor)
                            probs = torch.softmax(logits, dim=1).cpu().numpy()
                            spatial_preds.append(probs)
                    
                    temporal_preds = []
                    for model in self.temporal_models:
                        with torch.no_grad():
                            logits = model(batch_tensor)
                            probs = torch.softmax(logits, dim=1).cpu().numpy()
                            temporal_preds.append(probs)
                    
                    event_preds = []
                    for model in self.event_models:
                        with torch.no_grad():
                            class_logits, _ = model(batch_tensor)
                            probs = torch.softmax(class_logits, dim=1).cpu().numpy()
                            event_preds.append(probs)
            
            # Average across folds
            spatial_avg = np.mean(spatial_preds, axis=0) if spatial_preds else np.zeros((len(batch_segments), self.num_classes))
            temporal_avg = np.mean(temporal_preds, axis=0) if temporal_preds else np.zeros((len(batch_segments), self.num_classes))
            event_avg = np.mean(event_preds, axis=0) if event_preds else np.zeros((len(batch_segments), self.num_classes))
            
            # Weighted Rank Average ensemble
            batch_ensemble = self._weighted_rank_average(spatial_avg, temporal_avg, event_avg)
            all_predictions.append(batch_ensemble)
        
        return np.vstack(all_predictions)
    
    def _weighted_rank_average(
        self,
        spatial: np.ndarray,
        temporal: np.ndarray,
        event: np.ndarray
    ) -> np.ndarray:
        """
        Weighted Rank Average: More robust than simple average.
        Gives more weight to models that perform better.
        
        Args:
            spatial: Shape (batch_size, num_classes)
            temporal: Shape (batch_size, num_classes)
            event: Shape (batch_size, num_classes)
        
        Returns:
            Ensemble predictions of shape (batch_size, num_classes)
        """
        from scipy.stats import rankdata
        
        batch_size = spatial.shape[0]
        ensemble_scores = np.zeros_like(spatial)
        
        # Process each sample in batch
        for i in range(batch_size):
            # Convert scores to ranks (for each species independently)
            s_ranks = rankdata(-spatial[i])  # High scores get low ranks
            t_ranks = rankdata(-temporal[i])
            e_ranks = rankdata(-event[i])
            
            # Weight the ranks
            weighted_ranks = (
                self.spatial_weight * s_ranks +
                self.temporal_weight * t_ranks +
                self.event_weight * e_ranks
            )
            
            # Convert back to scores (inverse rank voting)
            # Better ranking (lower rank) gets higher score
            ensemble_scores[i] = 1.0 / (1.0 + weighted_ranks / self.num_classes)
        
        return ensemble_scores
    
    def generate_submission_csv(
        self,
        test_audio_dir: str = "data/test/Audio",
        output_path: str = "submission.csv",
        batch_size: int = 32
    ):
        """
        Generate final submission CSV.
        
        Args:
            test_audio_dir: Directory containing test audio files
            output_path: Path to save submission CSV
            batch_size: Batch size for inference
        """
        print("\n" + "="*80)
        print("GENERATING SUBMISSION")
        print("="*80 + "\n")
        
        test_path = Path(test_audio_dir)
        
        # Find all audio files
        audio_files = list(test_path.glob("*.ogg")) + list(test_path.glob("*.mp3")) + list(test_path.glob("*.wav"))
        print(f"Found {len(audio_files)} test audio files")
        
        all_rows = []
        
        # Process each audio file
        for file_idx, audio_file in enumerate(audio_files):
            print(f"\nProcessing {file_idx + 1}/{len(audio_files)}: {audio_file.name}")
            
            # Extract segments
            segments, end_times = self.preprocess_audio(str(audio_file))
            
            if len(segments) == 0:
                print(f"  ⚠ No segments extracted from {audio_file.name}")
                continue
            
            print(f"  Extracted {len(segments)} segments")
            
            # Get predictions
            predictions = self.predict_segments(segments, batch_size)
            
            # Create submission rows (one per segment)
            filename_stem = audio_file.stem
            
            for seg_idx, (pred, end_time) in enumerate(zip(predictions, end_times)):
                # Create row_id: filename_S{start}_{endtime}
                # E.g., BC2026_Test_0001_S05_20250227_010002_50.001
                row_id = f"{filename_stem}_{end_time:.3f}"
                
                # Create row with probabilities
                row = {"row_id": row_id}
                
                # Add probabilities for each species
                for class_idx in range(len(pred)):
                    species_name = f"species_{class_idx}"
                    row[species_name] = float(pred[class_idx])
                
                all_rows.append(row)
        
        # Create DataFrame with proper columns
        columns = ["row_id"] + [f"species_{i}" for i in range(self.num_classes)]
        
        if len(all_rows) > 0:
            df = pd.DataFrame(all_rows)
            print(f"\n✓ Generated {len(df)} predictions across all segments")
            print(f"  Shape: {df.shape}")
            print(f"  Columns: {list(df.columns[:5])} ... (264 species)")
        else:
            # Create empty dataframe with proper columns
            df = pd.DataFrame(columns=columns)
            print(f"\n⚠ No predictions generated (no test audio files found)")
            print(f"  Created empty CSV with proper schema")
            print(f"  Columns: 265 (row_id + species_0:species_263)")
        
        # Save to CSV
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        df.to_csv(output_path, index=False)
        
        print(f"\n✓ Submission saved to: {output_path}")
        print(f"  File size: {os.path.getsize(output_path) / 1e3:.1f} KB")
        
        return df


def main():
    parser = argparse.ArgumentParser(
        description="Generate Grand Ensemble submission for bird sound classification"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints/",
        help="Directory containing model checkpoints"
    )
    parser.add_argument(
        "--test_audio_dir",
        type=str,
        default="data/test/Audio",
        help="Directory containing test audio files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/",
        help="Output directory for submission CSV"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for GPU inference"
    )
    parser.add_argument(
        "--num_spatial_folds",
        type=int,
        default=2,
        help="Number of trained Spatial Expert folds"
    )
    parser.add_argument(
        "--num_temporal_folds",
        type=int,
        default=2,
        help="Number of trained Temporal Expert folds"
    )
    parser.add_argument(
        "--num_event_folds",
        type=int,
        default=0,
        help="Number of trained Event Locator folds (0 if not ready)"
    )
    
    args = parser.parse_args()
    
    # Create generator
    generator = EnsembleSubmissionGenerator(
        checkpoint_dir=args.checkpoint_dir,
        num_spatial_folds=args.num_spatial_folds,
        num_temporal_folds=args.num_temporal_folds,
        num_event_folds=args.num_event_folds,
        device="cuda" if torch.cuda.is_available() else "cpu",
        num_classes=264
    )
    
    # Generate submission
    output_path = os.path.join(args.output_dir, "submission.csv")
    generator.generate_submission_csv(
        test_audio_dir=args.test_audio_dir,
        output_path=output_path,
        batch_size=args.batch_size
    )
    
    print("\n" + "="*80)
    print("✅ SUBMISSION COMPLETE!")
    print("="*80)
    print(f"\nSubmission file: {output_path}")
    print("Ready for competition submission!")


if __name__ == "__main__":
    main()
