"""
Weight Bridge Script: Download and cache pretrained weights for AST (Temporal Expert)

This script must be run while internet is active to download the vit_base_patch16_224
pretrained weights from HuggingFace Hub. The weights will be cached locally in your
Windows User profile (.cache/huggingface/hub) and reused for all subsequent training runs.

Purpose:
--------
Resolves the "getaddrinfo failed" error by pre-downloading the model weights
before training on a potentially disconnected or restricted network.

Usage:
------
    python fix_weights.py

Expected Output:
----------------
    Connecting to HuggingFace Hub...
    ✅ SUCCESS: Temporal Expert weights are now cached locally.

Then you can run training with:
    python -m train --batch_size 4 --num_epochs 2 --num_folds 2 --models temporal
"""

import timm
import torch

def download_ast_weights():
    """Download and cache the AST (Temporal Expert) pretrained weights"""
    print("="*80)
    print("WEIGHT BRIDGE: Downloading AST Temporal Expert Weights")
    print("="*80)
    print()
    print("Connecting to HuggingFace Hub...")
    print("This model name is required by model_architectures.py:")
    print("  'vit_base_patch16_224'")
    print()
    
    try:
        # This exact model name is required by your model_architectures.py
        # The model will be downloaded and cached in ~/.cache/huggingface/hub/
        print("[*] Creating model with pretrained weights...")
        model = timm.create_model(
            'vit_base_patch16_224',
            pretrained=True,
            in_chans=1,
            num_classes=0
        )
        print()
        print("✅ SUCCESS: Temporal Expert weights are now cached locally.")
        print()
        print("Model Details:")
        print(f"  - Model Name: vit_base_patch16_224")
        print(f"  - Model Size: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
        print(f"  - Device: {'CUDA (GPU)' if torch.cuda.is_available() else 'CPU'}")
        if torch.cuda.is_available():
            print(f"  - GPU: {torch.cuda.get_device_name(0)}")
        print()
        print("Cache Location:")
        print("  Windows: %USERPROFILE%\\.cache\\huggingface\\hub\\")
        print("  Linux:   ~/.cache/huggingface/hub/")
        print("  macOS:   ~/Library/Caches/huggingface/hub/")
        print()
        print("✅ You can now run training without internet connection!")
        print()
        print("Next Steps:")
        print("  1. Disconnect internet (optional)")
        print("  2. Run training with reduced batch size for RTX 3050:")
        print()
        print("     python -m train --batch_size 4 --num_epochs 2 --num_folds 2 --models temporal")
        print()
        print("Parameters Explained:")
        print("  --batch_size 4     : Small batch for 6GB VRAM GPU")
        print("  --num_epochs 2     : Fewer epochs for quick testing")
        print("  --num_folds 2      : Fewer folds to save time")
        print("  --models temporal  : Only train Temporal Expert (skip Spatial)")
        print()
        
        return True
        
    except Exception as e:
        print()
        print("❌ ERROR: Could not download weights from HuggingFace Hub")
        print(f"Details: {str(e)}")
        print()
        print("Troubleshooting:")
        print("  1. Check your internet connection is active")
        print("  2. Check HuggingFace Hub is not blocked by firewall/proxy")
        print("  3. Try again in a few moments (service might be temporarily unavailable)")
        print()
        return False


if __name__ == "__main__":
    success = download_ast_weights()
    exit(0 if success else 1)
