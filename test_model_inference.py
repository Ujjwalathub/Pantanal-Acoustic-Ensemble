"""Quick Model Inference Test - Test trained model on sample data"""
import torch
import numpy as np
from torch.utils.data import DataLoader
from config.config import CONFIG, AudioConfig
from data.dataset import BirdSoundDataset
from models.model_architectures import SpatialExpertEfficientNet


def test_model_inference():
    """Test model inference on the dataset"""
    print(f"\n{'='*80}")
    print(f"MODEL INFERENCE TEST")
    print(f"{'='*80}\n")
    
    # Load training dataset to get number of classes
    print("Loading training dataset...")
    train_dataset = BirdSoundDataset(
        data_dir="data/",
        split="train",
        audio_config=CONFIG.audio,
        use_cache=True,
        cache_dir="cache/",
        augment=False
    )
    num_classes = train_dataset.get_num_classes()
    print(f"✓ Loaded {len(train_dataset)} training samples")
    print(f"✓ Number of classes: {num_classes}")
    
    # Create dataloader
    test_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )
    
    # Initialize model
    print("\nInitializing Spatial Expert (EfficientNet-B0) model...")
    model = SpatialExpertEfficientNet(
        num_classes=num_classes,
        pretrained=True
    )
    
    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    print(f"✓ Model initialized on {device}")
    
    print(f"\nRunning inference on training set (first 100 samples)...")
    all_predictions = []
    all_filenames = []
    
    with torch.no_grad():
        for batch_idx, (mel_specs, labels, filenames) in enumerate(test_loader):
            if batch_idx >= 13:  # Limit to ~100 samples (13 batches of 8)
                break
            
            mel_specs = mel_specs.to(device)
            
            # Forward pass
            logits = model(mel_specs)
            predictions = torch.argmax(logits, dim=1)
            
            batch_predictions = predictions.cpu().numpy()
            all_predictions.extend(batch_predictions)
            all_filenames.extend(filenames)
            
            if (batch_idx + 1) % 5 == 0:
                print(f"  Processed {min((batch_idx + 1) * 8, len(train_dataset))} samples")
    
    # Display results
    print(f"\n{'='*80}")
    print(f"INFERENCE RESULTS")
    print(f"{'='*80}\n")
    
    label_to_name = train_dataset.get_label_info()
    
    print(f"Sample Predictions (first 10):")
    print(f"{'Filename':<30} {'Predicted Class':<30}")
    print("-" * 60)
    
    for i in range(min(10, len(all_filenames))):
        pred_class = all_predictions[i]
        pred_name = label_to_name.get(pred_class, f"Unknown ({pred_class})")
        filename = all_filenames[i][:28]
        print(f"{filename:<30} {pred_name:<30}")
    
    print(f"\n✓ Inference complete! Processed {len(all_predictions)} samples")
    print(f"{'='*80}\n")
    
    return all_predictions, all_filenames


if __name__ == "__main__":
    test_model_inference()
