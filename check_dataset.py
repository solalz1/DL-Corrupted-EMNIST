#!/usr/bin/env python3
"""Quick script to check what's in the dataset file"""

import numpy as np
import sys

if len(sys.argv) > 1:
    filepath = sys.argv[1]
else:
    filepath = 'all_imagesfinal.npz'

print(f"Loading: {filepath}")
print("=" * 60)

try:
    data = np.load(filepath)
    print(f"\n✓ File loaded successfully!")
    print(f"\nKeys in dataset: {list(data.keys())}")
    print("\nDetails:")
    print("-" * 60)
    
    for key in data.keys():
        arr = data[key]
        print(f"\n{key}:")
        print(f"  Shape: {arr.shape}")
        print(f"  Dtype: {arr.dtype}")
        print(f"  Range: [{arr.min():.4f}, {arr.max():.4f}]")
        print(f"  Mean: {arr.mean():.4f}")
        print(f"  Std: {arr.std():.4f}")
        
        # Try to infer what this might be
        if len(arr.shape) == 3 and arr.shape[1] == arr.shape[2]:
            print(f"  → Likely: Images ({arr.shape[0]} images of size {arr.shape[1]}x{arr.shape[2]})")
        elif len(arr.shape) == 1:
            print(f"  → Likely: Labels or 1D data ({arr.shape[0]} values)")
        elif len(arr.shape) == 4:
            print(f"  → Likely: Images with channels ({arr.shape[0]} images)")
    
    print("\n" + "=" * 60)
    print("\n✓ Use these key names in your code!")
    
except FileNotFoundError:
    print(f"\n✗ Error: File '{filepath}' not found")
    print("Make sure the file is in the current directory")
except Exception as e:
    print(f"\n✗ Error loading file: {e}")

