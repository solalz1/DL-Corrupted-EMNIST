# Quick Reference Card 🚀

## 🎯 **Getting Started**

```bash
# 1. Install UV (one-time)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Setup project
cd "/Users/solalzana/Desktop/DSB - A2/Deep Learning/Final Project"
uv sync

# 3. Run notebooks
uv run jupyter notebook
```

---

## ⚡ **UV Commands**

| Task | Command |
|------|---------|
| Install dependencies | `uv sync` |
| Add package | `uv add package-name` |
| Remove package | `uv remove package-name` |
| Run script | `uv run python script.py` |
| Run Jupyter | `uv run jupyter notebook` |
| Update all | `uv sync --upgrade` |

---

## 📓 **Running Notebooks**

```bash
# Start Jupyter
uv run jupyter notebook

# Open in browser:
# - 1_data_exploration.ipynb
# - 2_anomaly_detection.ipynb
# - 3_dataset_recovery.ipynb
```

---

## 🐍 **Running Python Scripts**

```bash
# Run all parts
uv run python run_all.py

# Or individually
uv run python 1_data_exploration.py
uv run python 2_anomaly_detection.py
uv run python 3_dataset_recovery.py
```

---

## 🔧 **Troubleshooting**

| Issue | Solution |
|-------|----------|
| UV not found | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Dependencies broken | `rm -rf .venv uv.lock && uv sync` |
| Package missing | `uv add package-name` |
| Python version | Check `.python-version` file |

---

## 📁 **Key Files**

- `pyproject.toml` - Dependencies & config
- `.python-version` - Python version (3.11)
- `uv.lock` - Lock file (don't edit manually)
- `.venv/` - Virtual environment (auto-created)

---

## 🎓 **Traditional Method (if not using UV)**

```bash
# Setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run
jupyter notebook
# or
python run_all.py
```

---

## ✅ **Verify Installation**

```bash
uv run python -c "import numpy, torch, sklearn; print('✓ Success!')"
```

---

## 📚 **Documentation**

- `UV_SETUP.md` - Detailed UV guide
- `INSTALL.md` - Installation troubleshooting
- `README.md` - Project overview
- `QUICKSTART.md` - Quick start guide

---

## 🎯 **Most Common Workflow**

```bash
# Day 1: Setup
uv sync

# Every day: Run notebooks
uv run jupyter notebook

# That's it! 🎉
```

