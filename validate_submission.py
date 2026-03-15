"""
Submission Validation Script

Validates that your submission.csv meets all competition requirements:
- Correct number of rows (7201: 1 header + 7200 segments)
- Correct number of columns (265: row_id + 264 species)
- All probabilities in [0.0, 1.0]
- Proper row_id format
- No duplicates
"""

import pandas as pd
import numpy as np
import argparse
import sys
from pathlib import Path


def validate_submission(csv_path: str, verbose: bool = True):
    """
    Validate submission CSV format.
    
    Args:
        csv_path: Path to submission CSV
        verbose: Print detailed output
    
    Returns:
        Tuple of (is_valid, errors, warnings)
    """
    errors = []
    warnings = []
    
    print("\n" + "="*80)
    print("SUBMISSION VALIDATION")
    print("="*80 + "\n")
    
    # Check file exists
    if not Path(csv_path).exists():
        errors.append(f"File not found: {csv_path}")
        return False, errors, warnings
    
    print(f"✓ File exists: {csv_path}")
    print(f"  File size: {Path(csv_path).stat().st_size / 1e6:.1f} MB\n")
    
    # Load CSV
    try:
        df = pd.read_csv(csv_path)
        print(f"✓ CSV loaded successfully")
        print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")
    except Exception as e:
        errors.append(f"Failed to load CSV: {e}")
        return False, errors, warnings
    
    # === COLUMN CHECKS ===
    print("Checking columns...")
    
    # Should have 265 columns: row_id + 264 species
    if df.shape[1] != 265:
        errors.append(f"Expected 265 columns, got {df.shape[1]}")
    else:
        print(f"✓ Correct number of columns: 265 (row_id + 264 species)")
    
    # Check row_id column exists
    if "row_id" not in df.columns:
        errors.append("Missing 'row_id' column")
    else:
        print(f"✓ 'row_id' column present")
    
    # Check species columns
    expected_species = [f"species_{i}" for i in range(264)]
    missing_species = [s for s in expected_species if s not in df.columns]
    
    if missing_species:
        errors.append(f"Missing {len(missing_species)} species columns")
        if len(missing_species) <= 10:
            print(f"   Missing: {missing_species}")
    else:
        print(f"✓ All 264 species columns present\n")
    
    # === ROW CHECKS ===
    print("Checking rows...")
    
    # Should have 7201 rows (header + 7200 segments = 600 files × 12 segments)
    expected_rows = 7200
    if df.shape[0] != expected_rows:
        warnings.append(f"Expected {expected_rows} rows, got {df.shape[0]}")
        print(f"⚠ Row count: {df.shape[0]} (expected {expected_rows})")
        if df.shape[0] < expected_rows:
            print(f"   Missing: {expected_rows - df.shape[0]} rows")
    else:
        print(f"✓ Correct number of rows: {df.shape[0]}")
    
    # Check for duplicates
    duplicate_rows = df["row_id"].duplicated().sum()
    if duplicate_rows > 0:
        errors.append(f"Found {duplicate_rows} duplicate row_ids")
        print(f"✗ Duplicate row_ids: {duplicate_rows}")
    else:
        print(f"✓ No duplicate row_ids\n")
    
    # === DATA VALUE CHECKS ===
    print("Checking data values...")
    
    # Get probability columns
    species_cols = [col for col in df.columns if col.startswith("species_")]
    probs = df[species_cols].astype(float)
    
    # Check range [0, 1]
    below_min = (probs < 0).sum().sum()
    above_max = (probs > 1).sum().sum()
    
    if below_min > 0:
        errors.append(f"Found {below_min} values below 0.0")
    if above_max > 0:
        errors.append(f"Found {above_max} values above 1.0")
    
    if below_min == 0 and above_max == 0:
        print(f"✓ All probabilities in range [0.0, 1.0]")
    
    # Check for NaN/Inf
    nan_count = probs.isna().sum().sum()
    inf_count = np.isinf(probs.values).sum()
    
    if nan_count > 0:
        errors.append(f"Found {nan_count} NaN values")
    if inf_count > 0:
        errors.append(f"Found {inf_count} infinite values")
    
    if nan_count == 0 and inf_count == 0:
        print(f"✓ No NaN or infinite values\n")
    
    # === ROW_ID FORMAT CHECKS ===
    print("Checking row_id format...")
    
    # row_id format: filename_endtime
    # Examples: BC2026_Test_0001_S05_20250227_010002_5.000
    
    # Check format of first few row_ids
    sample_size = min(3, len(df))
    for idx in range(sample_size):
        row_id = df.iloc[idx]["row_id"]
        parts = str(row_id).rsplit("_", 1)
        
        if len(parts) != 2:
            errors.append(f"Invalid row_id format: {row_id}")
        else:
            try:
                end_time = float(parts[1])
                if end_time <= 0 or end_time > 60:
                    warnings.append(f"Unusual end_time: {end_time} (expected 0-60)")
            except ValueError:
                errors.append(f"Can't parse end_time in: {row_id}")
    
    if not errors:
        print(f"✓ row_id format looks correct\n")
    
    # === PROBABILITY STATISTICS ===
    print("Probability statistics:")
    print(f"  Min: {probs.min().min():.6f}")
    print(f"  Max: {probs.max().max():.6f}")
    print(f"  Mean: {probs.values.mean():.6f}")
    print(f"  Median: {np.median(probs.values):.6f}\n")
    
    # === SUMMARY ===
    print("="*80)
    if errors:
        print(f"\n❌ VALIDATION FAILED: {len(errors)} error(s)\n")
        for err in errors:
            print(f"  ✗ {err}")
        is_valid = False
    else:
        print(f"\n✅ VALIDATION PASSED!")
        is_valid = True
    
    if warnings:
        print(f"\n⚠ {len(warnings)} warning(s):")
        for warn in warnings:
            print(f"  ⚠ {warn}")
    
    # === READINESS CHECK ===
    print("\n" + "="*80)
    if is_valid:
        print("✅ READY FOR SUBMISSION!")
        print("="*80)
        print("\nNext steps:")
        print("  1. Go to: https://www.kaggle.com/competitions/birdclef-2026")
        print("  2. Click 'Submit predictions'")
        print(f"  3. Upload: {csv_path}")
        print("  4. Wait for score to appear (~5 minutes)")
    else:
        print("❌ FIX ISSUES BEFORE SUBMISSION")
        print("="*80)
    
    return is_valid, errors, warnings


def main():
    parser = argparse.ArgumentParser(description="Validate submission CSV format")
    parser.add_argument(
        "--csv",
        type=str,
        default="outputs/submission.csv",
        help="Path to submission CSV file"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress detailed output"
    )
    
    args = parser.parse_args()
    
    is_valid, errors, warnings = validate_submission(args.csv, verbose=not args.quiet)
    
    # Exit with appropriate code
    sys.exit(0 if is_valid else 1)


if __name__ == "__main__":
    main()
