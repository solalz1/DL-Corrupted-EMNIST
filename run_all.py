"""
Master Script: Run Complete Pipeline
Executes all parts of the Altered EMNIST analysis sequentially
"""

import sys
import subprocess
import time

def run_script(script_name, description):
    """Run a Python script and handle errors"""
    print("\n" + "="*80)
    print(f"RUNNING: {description}")
    print("="*80 + "\n")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )
        
        elapsed_time = time.time() - start_time
        print(f"\n✓ {description} completed successfully in {elapsed_time:.2f} seconds")
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed_time = time.time() - start_time
        print(f"\n✗ {description} failed after {elapsed_time:.2f} seconds")
        print(f"Error: {e}")
        return False
    except KeyboardInterrupt:
        print(f"\n\n✗ {description} interrupted by user")
        return False

def main():
    """Run the complete pipeline"""
    print("="*80)
    print("ALTERED EMNIST: COMPLETE ANALYSIS PIPELINE")
    print("="*80)
    print("\nThis script will run all parts of the analysis:")
    print("  1. Data Exploration & Corruption Analysis")
    print("  2. Unsupervised Anomaly Detection")
    print("  3. Dataset Recovery & Reconstruction")
    print("\nPress Ctrl+C at any time to stop.\n")
    
    input("Press Enter to start...")
    
    pipeline_start = time.time()
    
    # Part 1: Data Exploration
    success = run_script(
        "1_data_exploration.py",
        "Part 1: Data Exploration & Corruption Analysis"
    )
    if not success:
        print("\n⚠ Warning: Part 1 failed. Continuing anyway...")
    
    # Part 2: Anomaly Detection
    success = run_script(
        "2_anomaly_detection.py",
        "Part 2: Unsupervised Anomaly Detection"
    )
    if not success:
        print("\n⚠ Warning: Part 2 failed. Stopping pipeline.")
        return
    
    # Part 3: Dataset Recovery
    success = run_script(
        "3_dataset_recovery.py",
        "Part 3: Dataset Recovery & Reconstruction"
    )
    if not success:
        print("\n⚠ Warning: Part 3 failed.")
    
    # Summary
    total_time = time.time() - pipeline_start
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE")
    print("="*80)
    print(f"\nTotal execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print("\nGenerated files:")
    print("  - processed_data.npz")
    print("  - anomaly_detection_results.npz")
    print("  - conv_autoencoder.pth")
    print("  - recovery_results.npz")
    print("\nNext steps:")
    print("  - Review the visualizations and console output")
    print("  - Examine saved results files")
    print("  - Read README.md for detailed methodology")
    print("="*80)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user.")
        sys.exit(1)

