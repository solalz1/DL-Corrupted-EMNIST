# Setup with UV (Recommended) ⚡

`uv` is a blazingly fast Python package installer and resolver written in Rust. It's 10-100x faster than pip!

---

## 🚀 **Quick Start with UV**

### **Step 1: Install UV (if you haven't already)**

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with Homebrew
brew install uv

# Or with pip
pip install uv
```

### **Step 2: Setup Project**

```bash
# Navigate to project
cd "/Users/solalzana/Desktop/DSB - A2/Deep Learning/Final Project"

# Sync dependencies (creates venv and installs everything)
uv sync
```

That's it! 🎉

---

## 📦 **What `uv sync` Does**

1. ✅ Creates a virtual environment (`.venv/`)
2. ✅ Installs all dependencies from `pyproject.toml`
3. ✅ Creates/updates `uv.lock` for reproducible builds
4. ✅ Much faster than pip (10-100x!)

---

## 🎯 **Common UV Commands**

### **Install Dependencies**
```bash
# Sync all dependencies
uv sync

# Sync with dev dependencies
uv sync --extra dev
```

### **Add New Package**
```bash
# Add a package
uv add package-name

# Add dev dependency
uv add --dev package-name
```

### **Remove Package**
```bash
uv remove package-name
```

### **Run Commands in Environment**
```bash
# Run Python script
uv run python script.py

# Run Jupyter
uv run jupyter notebook

# Run any command
uv run <command>
```

### **Activate Virtual Environment**
```bash
# Traditional activation (if you prefer)
source .venv/bin/activate

# Then run normally
jupyter notebook
python 1_data_exploration.py
```

---

## 🎓 **Running the Project with UV**

### **Option 1: Direct Run (No Activation Needed)**

```bash
# Start Jupyter
uv run jupyter notebook

# Or run Python scripts
uv run python 1_data_exploration.py
uv run python 2_anomaly_detection.py
uv run python 3_dataset_recovery.py

# Or run all
uv run python run_all.py
```

### **Option 2: Activate Environment First**

```bash
# Activate
source .venv/bin/activate

# Then run normally
jupyter notebook
python run_all.py

# Deactivate when done
deactivate
```

---

## 🔄 **Update Dependencies**

```bash
# Update all packages to latest compatible versions
uv sync --upgrade

# Update specific package
uv add package-name --upgrade
```

---

## 🧹 **Clean Setup**

If you want to start fresh:

```bash
# Remove virtual environment
rm -rf .venv uv.lock

# Sync again (creates fresh environment)
uv sync
```

---

## 📊 **Why UV is Better**

| Feature | uv | pip | conda |
|---------|----|----|-------|
| **Speed** | ⚡ 10-100x faster | Slow | Medium |
| **Lock File** | ✅ Yes | ❌ No | ✅ Yes |
| **Disk Space** | ✅ Shared cache | ❌ Duplicates | ❌ Large |
| **Resolver** | ✅ Modern | ⚠️ Old | ✅ Good |
| **Cross-platform** | ✅ Yes | ✅ Yes | ✅ Yes |

---

## 🎯 **Project Structure with UV**

```
Final Project/
├── pyproject.toml          # Project config & dependencies
├── .python-version         # Python version (3.11)
├── uv.lock                 # Lock file (auto-generated)
├── .venv/                  # Virtual environment (auto-created)
│
├── 1_data_exploration.ipynb
├── 2_anomaly_detection.ipynb
├── 3_dataset_recovery.ipynb
│
├── utils.py
├── anomaly_detection.py
├── dataset_recovery.py
├── evaluation.py
│
└── README.md
```

---

## 🔧 **Troubleshooting**

### **UV not found**
```bash
# Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# Restart terminal
```

### **Python version mismatch**
```bash
# UV will use Python 3.11 (specified in .python-version)
# If you need different version:
echo "3.10" > .python-version
uv sync
```

### **Package conflict**
```bash
# UV has better resolver than pip
# Usually just works, but if issues:
uv sync --reinstall
```

---

## 📝 **Editing Dependencies**

Just edit `pyproject.toml` and run:

```bash
uv sync
```

Example - add a new package:

```toml
dependencies = [
    "numpy>=1.24.0,<2.0.0",
    "matplotlib>=3.7.0",
    # ... other packages ...
    "your-new-package>=1.0.0",  # Add here
]
```

Then:
```bash
uv sync
```

---

## 🎉 **Complete Workflow**

```bash
# 1. Initial setup
uv sync

# 2. Run notebooks
uv run jupyter notebook

# 3. Or run scripts
uv run python run_all.py

# 4. Add new dependency if needed
uv add new-package

# 5. Done!
```

---

## 💡 **Pro Tips**

1. **Commit `uv.lock`** - Ensures reproducible builds
2. **Don't commit `.venv/`** - Already in `.gitignore`
3. **Use `uv run`** - No need to activate environment
4. **Share `pyproject.toml`** - Others can `uv sync` instantly

---

## 🆚 **UV vs Traditional Methods**

### **Old Way (pip):**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt  # Slow! 😴
```

### **New Way (uv):**
```bash
uv sync  # Fast! ⚡
```

That's it! UV handles everything.

---

## ✅ **Verification**

After `uv sync`, test it:

```bash
uv run python -c "import numpy, torch, sklearn; print('✓ All packages installed!')"
```

---

## 🚀 **Ready to Go!**

Now you can:

```bash
# Start Jupyter
uv run jupyter notebook

# Or run everything
uv run python run_all.py
```

Enjoy the speed! ⚡🎉

