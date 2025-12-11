# Project Workflow

## 📊 Visual Workflow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    ALTERED EMNIST DATASET                        │
│                         (corrupted)                              │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                  PART 1: DATA EXPLORATION                        │
│                  (1_data_exploration.py)                         │
├─────────────────────────────────────────────────────────────────┤
│  • Load and visualize dataset                                   │
│  • Compute statistics (mean, std, min, max)                     │
│  • Analyze pixel distributions                                  │
│  • Detect outliers                                              │
│  • Identify corruption patterns                                 │
├─────────────────────────────────────────────────────────────────┤
│  Output: processed_data.npz                                     │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                PART 2: ANOMALY DETECTION                         │
│                (2_anomaly_detection.py)                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  TECHNIQUE 1: Convolutional Autoencoder                  │  │
│  │  • Train autoencoder on dataset                          │  │
│  │  • Compute reconstruction errors                         │  │
│  │  • Flag high-error samples as anomalies                  │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  TECHNIQUE 2: Isolation Forest                           │  │
│  │  • Apply PCA for dimensionality reduction                │  │
│  │  • Train isolation forest                                │  │
│  │  • Compute anomaly scores                                │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  TECHNIQUE 3: Statistical Detection                      │  │
│  │  • Compute per-image statistics                          │  │
│  │  • Identify statistical outliers                         │  │
│  │  • Flag anomalous samples                                │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  COMPARISON & CONSENSUS                                  │  │
│  │  • Compare detection results                             │  │
│  │  • Identify consensus anomalies                          │  │
│  │  • Analyze method overlap                                │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
├─────────────────────────────────────────────────────────────────┤
│  Output: anomaly_detection_results.npz, conv_autoencoder.pth   │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                  PART 3: DATASET RECOVERY                        │
│                  (3_dataset_recovery.py)                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  METHOD 1: Denoising Filters                            │  │
│  │  • Median filter                                         │  │
│  │  • Gaussian filter                                       │  │
│  │  • Bilateral filter                                      │  │
│  │  • Non-local means                                       │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  METHOD 2: Autoencoder Reconstruction                   │  │
│  │  • Pass through trained autoencoder                      │  │
│  │  • Project to clean manifold                             │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  METHOD 3: PCA Reconstruction                           │  │
│  │  • Project to principal components                       │  │
│  │  • Reconstruct from top components                       │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  METHOD 4: Hybrid Pipeline                              │  │
│  │  Step 1: Pixel value correction                         │  │
│  │  Step 2: Bilateral filtering                            │  │
│  │  Step 3: PCA reconstruction                             │  │
│  │  Step 4: Autoencoder reconstruction                     │  │
│  │  Step 5: Final normalization                            │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  METHOD 5: Outlier Removal                              │  │
│  │  • Identify severely corrupted samples                   │  │
│  │  • Remove unfixable samples                              │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  EVALUATION & COMPARISON                                │  │
│  │  • Compute reconstruction metrics                        │  │
│  │  • Compare all methods                                   │  │
│  │  • Identify best approach                                │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
├─────────────────────────────────────────────────────────────────┤
│  Output: recovery_results.npz                                   │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    RECOVERED DATASET                             │
│                  (improved quality)                              │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Data Flow

```
Input Dataset (.npz)
    │
    ├─→ Data Exploration
    │       │
    │       ├─→ Statistics
    │       ├─→ Visualizations
    │       └─→ Outlier Detection
    │
    ├─→ Anomaly Detection
    │       │
    │       ├─→ Autoencoder
    │       │       ├─→ Training
    │       │       └─→ Reconstruction Errors
    │       │
    │       ├─→ Isolation Forest
    │       │       ├─→ PCA
    │       │       └─→ Anomaly Scores
    │       │
    │       └─→ Statistical
    │               └─→ Outlier Scores
    │
    └─→ Dataset Recovery
            │
            ├─→ Filters
            ├─→ Autoencoder
            ├─→ PCA
            ├─→ Hybrid Pipeline
            └─→ Outlier Removal
                    │
                    └─→ Recovered Dataset
```

---

## 📁 File Dependencies

```
run_all.py
    │
    ├─→ 1_data_exploration.py
    │       ├─→ utils.py
    │       └─→ produces: processed_data.npz
    │
    ├─→ 2_anomaly_detection.py
    │       ├─→ utils.py
    │       ├─→ anomaly_detection.py
    │       ├─→ evaluation.py
    │       ├─→ reads: processed_data.npz
    │       └─→ produces: 
    │           ├─ anomaly_detection_results.npz
    │           └─ conv_autoencoder.pth
    │
    └─→ 3_dataset_recovery.py
            ├─→ utils.py
            ├─→ dataset_recovery.py
            ├─→ anomaly_detection.py
            ├─→ evaluation.py
            ├─→ reads:
            │   ├─ processed_data.npz
            │   ├─ anomaly_detection_results.npz
            │   └─ conv_autoencoder.pth
            └─→ produces: recovery_results.npz
```

---

## 🎯 Module Responsibilities

### utils.py
- Data loading
- Visualization functions
- Statistical analysis
- Helper utilities

### anomaly_detection.py
- Autoencoder models (Conv, Denoising, VAE)
- Isolation Forest detector
- Statistical detector
- Training and scoring functions

### dataset_recovery.py
- Denoising filters
- Pixel value correction
- PCA reconstruction
- Hybrid pipeline
- Outlier removal

### evaluation.py
- Reconstruction metrics
- Anomaly detection metrics
- Distribution metrics
- Visualization functions
- Comparison tools

---

## 🚀 Execution Flow

### Sequential Execution (run_all.py)

```
START
  │
  ├─→ Check Python version
  ├─→ Import dependencies
  │
  ├─→ Run Part 1: Data Exploration
  │       ├─→ Load dataset
  │       ├─→ Visualize samples
  │       ├─→ Compute statistics
  │       ├─→ Detect outliers
  │       └─→ Save processed_data.npz
  │
  ├─→ Run Part 2: Anomaly Detection
  │       ├─→ Load processed_data.npz
  │       ├─→ Train autoencoder
  │       ├─→ Compute reconstruction errors
  │       ├─→ Train isolation forest
  │       ├─→ Compute anomaly scores
  │       ├─→ Statistical detection
  │       ├─→ Compare methods
  │       └─→ Save results
  │
  ├─→ Run Part 3: Dataset Recovery
  │       ├─→ Load all previous results
  │       ├─→ Apply denoising filters
  │       ├─→ Autoencoder reconstruction
  │       ├─→ PCA reconstruction
  │       ├─→ Hybrid pipeline
  │       ├─→ Outlier removal
  │       ├─→ Evaluate all methods
  │       └─→ Save recovery_results.npz
  │
  └─→ Display summary
      └─→ END
```

---

## 🔍 Decision Points

### Part 1: Data Exploration

```
Load Dataset
    │
    ├─ Dataset exists? ──NO──→ Create synthetic dataset
    │       │
    │      YES
    │       │
    └───────┴──→ Analyze statistics
                     │
                     ├─→ Value range OK? ──NO──→ Flag corruption
                     ├─→ Distribution normal? ──NO──→ Flag corruption
                     └─→ Outliers present? ──YES──→ Flag samples
```

### Part 2: Anomaly Detection

```
For each sample:
    │
    ├─→ Autoencoder reconstruction error > threshold?
    │       │
    │      YES ──→ Mark as anomaly (Method 1)
    │
    ├─→ Isolation Forest score < threshold?
    │       │
    │      YES ──→ Mark as anomaly (Method 2)
    │
    └─→ Statistical score > threshold?
            │
           YES ──→ Mark as anomaly (Method 3)

Consensus: Anomaly if flagged by ≥2 methods
```

### Part 3: Dataset Recovery

```
For each sample:
    │
    ├─→ Is severely corrupted?
    │       │
    │      YES ──→ Remove (Method 5)
    │       │
    │       NO
    │       │
    └───────┴──→ Apply recovery pipeline
                     │
                     ├─→ Correct pixel values
                     ├─→ Apply denoising
                     ├─→ PCA reconstruction
                     ├─→ Autoencoder reconstruction
                     └─→ Final normalization

Compare all methods → Select best
```

---

## 📊 Output Artifacts

### Visualizations
- Sample images grid
- Distribution histograms
- Mean/std images
- Outlier samples
- Reconstruction comparisons
- Training curves
- Score distributions
- Method comparisons

### Data Files
- `processed_data.npz` - Preprocessed dataset
- `anomaly_detection_results.npz` - Detection results
- `conv_autoencoder.pth` - Trained model weights
- `recovery_results.npz` - Recovery results

### Console Output
- Dataset statistics
- Corruption patterns
- Training progress
- Anomaly counts
- Quality metrics
- Method comparisons

---

## ⏱️ Estimated Timings

### On CPU (typical laptop)
- Part 1: ~1-2 minutes
- Part 2: ~5-10 minutes
- Part 3: ~3-5 minutes
- **Total: ~10-15 minutes**

### On GPU (CUDA)
- Part 1: ~1 minute
- Part 2: ~2-3 minutes
- Part 3: ~2-3 minutes
- **Total: ~5-7 minutes**

---

## 🎓 Learning Path

### For Understanding the Code

1. **Start with:** README.md
   - Get overview of project
   - Understand objectives

2. **Then read:** QUICKSTART.md
   - Learn how to run the code
   - Understand expected outputs

3. **Deep dive:** APPROACH.md
   - Understand methodology
   - Learn rationale for choices

4. **Explore code:** utils.py → anomaly_detection.py → dataset_recovery.py
   - See implementation details
   - Understand algorithms

5. **Run experiments:** Modify parameters, try different methods
   - Hands-on learning
   - Develop intuition

---

## 🔧 Customization Points

### Easy Customizations
- Dataset path
- Threshold values
- Number of samples to process
- Visualization parameters

### Medium Customizations
- Model hyperparameters
- Filter parameters
- PCA components
- Pipeline stages

### Advanced Customizations
- Model architecture
- New anomaly detection methods
- New recovery techniques
- Custom evaluation metrics

---

## ✅ Quality Checks

### Before Running
- [ ] Python 3.8+ installed
- [ ] Dependencies installed
- [ ] Project files present
- [ ] Sufficient disk space

### During Execution
- [ ] No errors in console
- [ ] Visualizations appear
- [ ] Progress bars update
- [ ] Reasonable timings

### After Completion
- [ ] All output files created
- [ ] Visualizations saved/displayed
- [ ] Metrics are reasonable
- [ ] Results make sense

---

## 🎯 Success Criteria

### Technical Success
- ✅ Code runs without errors
- ✅ All parts complete successfully
- ✅ Results are reproducible
- ✅ Metrics show improvement

### Educational Success
- ✅ Understanding of anomaly detection
- ✅ Knowledge of recovery techniques
- ✅ Ability to evaluate methods
- ✅ Insight into trade-offs

### Project Success
- ✅ Meets all requirements
- ✅ Well-documented
- ✅ Demonstrates originality
- ✅ Shows chain of thought

---

**This workflow provides a complete picture of how the project operates from start to finish! 🚀**

