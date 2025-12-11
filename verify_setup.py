"""
Setup Verification Script
Run this to verify that everything is properly installed and configured
"""

import sys
import importlib

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required")
        return False
    print("✅ Python version OK")
    return True

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'numpy',
        'matplotlib',
        'seaborn',
        'sklearn',
        'torch',
        'torchvision',
        'scipy',
        'pandas',
        'tqdm',
        'cv2'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'cv2':
                importlib.import_module('cv2')
            else:
                importlib.import_module(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - NOT FOUND")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    print("\n✅ All dependencies installed")
    return True

def check_project_files():
    """Check if all project files exist"""
    import os
    
    required_files = [
        'utils.py',
        'anomaly_detection.py',
        'dataset_recovery.py',
        'evaluation.py',
        '1_data_exploration.py',
        '2_anomaly_detection.py',
        '3_dataset_recovery.py',
        'run_all.py',
        'requirements.txt',
        'README.md',
        'APPROACH.md',
        'QUICKSTART.md'
    ]
    
    missing = []
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} - NOT FOUND")
            missing.append(file)
    
    if missing:
        print(f"\n❌ Missing files: {', '.join(missing)}")
        return False
    
    print("\n✅ All project files present")
    return True

def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            return True
        else:
            print("ℹ️  CUDA not available (will use CPU)")
            return True
    except:
        print("⚠️  Could not check CUDA status")
        return True

def check_dataset():
    """Check if dataset file exists"""
    import os
    import glob
    
    npz_files = glob.glob('*.npz')
    
    if npz_files:
        print(f"✅ Found dataset file(s): {', '.join(npz_files)}")
        return True
    else:
        print("ℹ️  No .npz dataset found (will create synthetic dataset)")
        return True

def main():
    """Run all checks"""
    print("="*60)
    print("PROJECT SETUP VERIFICATION")
    print("="*60)
    
    print("\n1. Checking Python version...")
    python_ok = check_python_version()
    
    print("\n2. Checking dependencies...")
    deps_ok = check_dependencies()
    
    print("\n3. Checking project files...")
    files_ok = check_project_files()
    
    print("\n4. Checking CUDA...")
    cuda_ok = check_cuda()
    
    print("\n5. Checking dataset...")
    dataset_ok = check_dataset()
    
    print("\n" + "="*60)
    print("VERIFICATION SUMMARY")
    print("="*60)
    
    all_ok = python_ok and deps_ok and files_ok
    
    if all_ok:
        print("✅ All checks passed!")
        print("\nYou're ready to run the project:")
        print("  python run_all.py")
    else:
        print("❌ Some checks failed. Please fix the issues above.")
        return 1
    
    print("="*60)
    return 0

if __name__ == "__main__":
    sys.exit(main())

