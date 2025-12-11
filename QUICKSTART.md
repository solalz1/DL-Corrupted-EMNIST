# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Add Your Dataset

Place your `altered_emnist.npz` file in the project root directory.

**Don't have the dataset?** No problem! The code will automatically create a synthetic corrupted dataset for demonstration.

### Step 3: Run the Analysis

**Option A: Jupyter Notebooks (Recommended)**
```bash
jupyter notebook
# Then open and run the notebooks in order:
# 1. 1_data_exploration.ipynb
# 2. 2_anomaly_detection.ipynb
# 3. 3_dataset_recovery.ipynb
```

**Option B: Python Scripts**
```bash
# Part 1: Explore the data
python 1_data_exploration.py

# Part 2: Detect anomalies
python 2_anomaly_detection.py

# Part 3: Recover the dataset
python 3_dataset_recovery.py
```

**Option C: Run everything at once**
```bash
python run_all.py
```

### Step 4: Review Results

The scripts will:
- Display visualizations (plots will appear automatically)
- Print analysis results to console
- Save results to `.npz` files
- Save trained models to `.pth` files

---

## 📊 What You'll Get

### Visualizations
- Sample images from the dataset
- Distribution plots
- Anomaly detection results
- Recovery comparisons
- Training curves

### Saved Files
- `processed_data.npz` - Preprocessed dataset
- `anomaly_detection_results.npz` - Detection results
- `conv_autoencoder.pth` - Trained model
- `recovery_results.npz` - Recovery results

### Console Output
- Dataset statistics
- Corruption patterns identified
- Anomaly detection metrics
- Recovery quality metrics
- Method comparisons

---

## 🎯 Understanding the Output

### Part 1: Data Exploration

**What to look for:**
- Are there visible artifacts in sample images?
- What's the pixel value range?
- Are there outliers in the statistics?

**Key outputs:**
- Sample visualizations
- Statistical summaries
- Corruption pattern analysis

### Part 2: Anomaly Detection

**What to look for:**
- How many anomalies detected by each method?
- Do methods agree on which samples are anomalous?
- What do anomalous samples look like?

**Key outputs:**
- Reconstruction error distributions
- Anomaly scores
- Detected anomalies visualization
- Method comparison

### Part 3: Dataset Recovery

**What to look for:**
- Which recovery method works best?
- How much improvement over corrupted baseline?
- Are recovered images visually better?

**Key outputs:**
- Recovery method comparisons
- Quality metrics (MSE, PSNR, etc.)
- Visual before/after comparisons
- Hybrid pipeline stages

---

## 🔧 Customization

### Change Dataset Path

Edit `1_data_exploration.py`:
```python
dataset_path = 'your_dataset.npz'  # Line 18
```

### Adjust Anomaly Detection Threshold

Edit `2_anomaly_detection.py`:
```python
threshold_conv = np.percentile(train_errors_conv, 90)  # Change 90 to your value
```

### Modify Recovery Pipeline

Edit `3_dataset_recovery.py`:
```python
recovery_results = pipeline.recover(
    test_images[:100],
    use_denoising=True,      # Toggle denoising
    use_autoencoder=True,    # Toggle autoencoder
    use_pca=True,            # Toggle PCA
    denoise_method='bilateral'  # Change filter type
)
```

### Change Model Architecture

Edit `anomaly_detection.py`:
```python
conv_ae = ConvAutoencoder(
    input_channels=1, 
    latent_dim=64  # Change latent dimension
)
```

### Adjust Training Parameters

Edit `2_anomaly_detection.py`:
```python
history_conv = train_autoencoder(
    conv_ae, train_images, 
    epochs=30,              # Change number of epochs
    batch_size=128,         # Change batch size
    learning_rate=0.001,    # Change learning rate
    device=device
)
```

---

## 📖 Documentation

- **README.md** - Project overview and methodology
- **APPROACH.md** - Detailed chain of thought and rationale
- **This file** - Quick start guide

---

## ❓ Troubleshooting

### "File not found" error
- Make sure your `.npz` file is in the project root
- Check the filename in `1_data_exploration.py`
- Or let the code create a synthetic dataset

### "CUDA out of memory" error
- The code will automatically use CPU if GPU is unavailable
- Reduce batch size in training
- Process fewer samples at once

### Plots not showing
- Make sure you're not running in a headless environment
- Try adding `plt.show()` if needed
- Check that matplotlib backend is configured correctly

### Import errors
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version (3.8+ required)
- Verify virtual environment is activated

### Slow execution
- Use GPU if available (CUDA)
- Reduce number of samples processed
- Reduce number of epochs
- Skip expensive methods (e.g., non-local means denoising)

---

## 💡 Tips

1. **Start small:** Test on a subset of data first
2. **Visual inspection:** Look at the plots, not just metrics
3. **Iterate:** Try different parameters and methods
4. **Document:** Note what works and what doesn't
5. **Compare:** Always compare against baseline

---

## 🎓 Learning Resources

### Understanding the Methods

**Autoencoders:**
- [Deep Learning Book - Chapter 14](http://www.deeplearningbook.org/)
- [Stanford CS231n - Lecture 13](http://cs231n.stanford.edu/)

**Isolation Forest:**
- [Original Paper](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)

**Image Denoising:**
- [Image Denoising Survey](https://arxiv.org/abs/1912.13171)
- [OpenCV Denoising Tutorial](https://docs.opencv.org/master/d5/d69/tutorial_py_non_local_means.html)

### EMNIST Dataset

- [EMNIST Paper](https://arxiv.org/abs/1702.05373)
- [Dataset Website](https://www.nist.gov/itl/products-and-services/emnist-dataset)

---

## 📞 Need Help?

1. Check the documentation (README.md, APPROACH.md)
2. Review the code comments
3. Try the troubleshooting section above
4. Experiment with different parameters

---

## ✅ Checklist

Before running:
- [ ] Dependencies installed
- [ ] Dataset file in place (or ready to use synthetic)
- [ ] Enough disk space for results (~100MB)
- [ ] Python 3.8+ installed

After running:
- [ ] All scripts completed successfully
- [ ] Visualizations reviewed
- [ ] Results files generated
- [ ] Understand the findings

---

## 🎉 You're Ready!

Run `python run_all.py` and watch the magic happen!

The entire pipeline takes about 5-15 minutes depending on your hardware and dataset size.

Enjoy exploring the altered EMNIST dataset! 🚀

