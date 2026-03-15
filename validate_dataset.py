"""Data Validation Script - Check dataset integrity"""
import os
import argparse
from utils.utils import AudioFileValidator, DatasetPreparation


def main():
    parser = argparse.ArgumentParser(description="Validate bird sound dataset")
    parser.add_argument("--data_dir", type=str, default="data/",
                        help="Path to data directory")
    parser.add_argument("--verbose", action="store_true",
                        help="Print detailed information")
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print(f"BIRD SOUND DATASET VALIDATION")
    print(f"{'='*80}\n")
    
    # Validate directory structure
    print(f"Validating dataset in: {args.data_dir}\n")
    
    is_valid, stats = AudioFileValidator.validate_dataset_directory(args.data_dir)
    
    print(f"Dataset Statistics:")
    print(f"  Total Files: {stats['total_files']}")
    print(f"  Valid Files: {stats['valid_files']}")
    print(f"  Invalid Files: {stats['invalid_files']}")
    print()
    
    print(f"Species Distribution:")
    for species, count in sorted(stats['species_counts'].items()):
        print(f"  {species}: {count} samples")
    print()
    
    if stats['invalid_files'] > 0:
        print(f"❌ VALIDATION FAILED - {stats['invalid_files']} invalid files found!")
        if args.verbose and stats['error_messages']:
            print(f"\nError Messages:")
            for i, msg in enumerate(stats['error_messages'][:10], 1):
                print(f"  {i}. {msg}")
            if len(stats['error_messages']) > 10:
                print(f"  ... and {len(stats['error_messages']) - 10} more errors")
    else:
        print(f"✓ VALIDATION PASSED - All files are valid!")
    
    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    main()
