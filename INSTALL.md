# Installation Guide

## 🚨 **If you're getting numpy build errors, follow this guide!**

---

## ✅ **Recommended Installation Method**

### **Option 1: Virtual Environment (Best)**

```bash
# 1. Navigate to project directory
cd "/Users/solalzana/Desktop/DSB - A2/Deep Learning/Final Project"

# 2. Create virtual environment
python3 -m venv venv

# 3. Activate virtual environment
source venv/bin/activate

# 4. Upgrade pip (IMPORTANT!)
pip install --upgrade pip

# 5. Install numpy first (pre-built wheel)
pip install numpy

# 6. Install other packages
pip install matplotlib seaborn scikit-learn pandas scipy tqdm opencv-python jupyter notebook

# 7. Install PyTorch (choose based on your system)
# For Mac (Apple Silicon):
pip install torch torchvision

# For Mac (Intel):
pip install torch torchvision

# For Linux/Windows with CUDA:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 🍎 **Mac-Specific Fix (If numpy still fails)**

If you're on Mac and numpy won't install, you might need Xcode Command Line Tools:

```bash
# Install Xcode Command Line Tools
xcode-select --install

# Then try again
pip install numpy
```

---

## 🐍 **Option 2: Conda (Easiest - No build issues)**

If you have Anaconda or Miniconda:

```bash
# Create conda environment
conda create -n emnist python=3.10 -y

# Activate it
conda activate emnist

# Install packages (conda handles pre-built binaries)
conda install numpy matplotlib seaborn scikit-learn pandas scipy tqdm jupyter notebook -y

# Install PyTorch
conda install pytorch torchvision -c pytorch -y

# Install opencv
pip install opencv-python
```

---

## 🔧 **Option 3: Install from Pre-built Wheels**

If building from source fails, use pre-built wheels:

```bash
# Activate your virtual environment first
source venv/bin/activate

# Install using pre-built wheels (no compilation needed)
pip install --only-binary :all: numpy matplotlib seaborn scikit-learn pandas scipy

# Install remaining packages
pip install tqdm opencv-python jupyter notebook torch torchvision
```

---

## 🆘 **Troubleshooting Common Errors**

### **Error: "Failed to build numpy"**

**Solution:**
```bash
# Make sure pip is up to date
pip install --upgrade pip setuptools wheel

# Install numpy with pre-built wheel
pip install --only-binary :all: numpy
```

### **Error: "setuptools.build_meta not found"**

**Solution:**
```bash
# Fix setuptools first
pip install --upgrade setuptools wheel

# Then install packages
pip install -r requirements.txt
```

### **Error: "Permission denied"**

**Solution:**
```bash
# Use --user flag
pip install --user -r requirements.txt

# OR use virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### **Error: "No module named 'pip._vendor.pyproject_hooks'"**

**Solution:**
```bash
# Reinstall pip
curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py
python3 get-pip.py

# Then try again
pip install -r requirements.txt
```

---

## ✅ **Verify Installation**

After installation, test if everything works:

```bash
python3 << 'EOF'
import sys
print(f"Python: {sys.version}")

try:
    import numpy as np
    print(f"✓ NumPy {np.__version__}")
except ImportError as e:
    print(f"✗ NumPy: {e}")

try:
    import matplotlib
    print(f"✓ Matplotlib {matplotlib.__version__}")
except ImportError as e:
    print(f"✗ Matplotlib: {e}")

try:
    import sklearn
    print(f"✓ Scikit-learn {sklearn.__version__}")
except ImportError as e:
    print(f"✗ Scikit-learn: {e}")

try:
    import torch
    print(f"✓ PyTorch {torch.__version__}")
except ImportError as e:
    print(f"✗ PyTorch: {e}")

try:
    import cv2
    print(f"✓ OpenCV {cv2.__version__}")
except ImportError as e:
    print(f"✗ OpenCV: {e}")

print("\n✅ All required packages are installed!")
EOF
```

---

## 🎯 **Quick Start After Installation**

Once everything is installed:

### **For Jupyter Notebooks:**
```bash
# Make sure virtual environment is activated
source venv/bin/activate  # if using venv

# Start Jupyter
jupyter notebook

# Open and run:
# 1. 1_data_exploration.ipynb
# 2. 2_anomaly_detection.ipynb
# 3. 3_dataset_recovery.ipynb
```

### **For Python Scripts:**
```bash
# Run all at once
python run_all.py

# Or run individually
python 1_data_exploration.py
python 2_anomaly_detection.py
python 3_dataset_recovery.py
```

---

## 💡 **Pro Tips**

1. **Always use a virtual environment** - Avoids conflicts with system packages
2. **Keep pip updated** - `pip install --upgrade pip`
3. **Use conda if available** - Handles binary dependencies better
4. **Install numpy first** - Other packages depend on it
5. **Check Python version** - Use Python 3.8-3.11 (3.13 might have compatibility issues)

---

## 🔄 **Start Fresh (Nuclear Option)**

If nothing works, start completely fresh:

```bash
# Remove old virtual environment
rm -rf venv

# Create new one
python3 -m venv venv

# Activate
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install packages one by one
pip install numpy
pip install matplotlib
pip install seaborn
pip install scikit-learn
pip install pandas
pip install scipy
pip install tqdm
pip install opencv-python
pip install jupyter
pip install notebook
pip install torch torchvision
```

---

## 📞 **Still Having Issues?**

If you're still stuck, try:

1. **Check Python version:**
   ```bash
   python3 --version
   ```
   Should be 3.8-3.11 (avoid 3.13 for now)

2. **Check pip version:**
   ```bash
   pip --version
   ```
   Should be 23.0 or higher

3. **Try minimal installation:**
   ```bash
   pip install numpy matplotlib jupyter notebook torch
   ```
   Then run just the notebooks (they'll tell you what's missing)

---

## ✨ **Success!**

Once you see all the checkmarks (✓) in the verification test, you're ready to go!

Run `jupyter notebook` and start exploring! 🚀

