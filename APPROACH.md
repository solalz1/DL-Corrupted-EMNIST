# Detailed Approach and Chain of Thought

## Project Goal

Given an altered EMNIST dataset with unknown corruptions, we aim to:
1. Identify the types of corruption present
2. Detect which samples are anomalous/corrupted
3. Recover/rebuild the dataset to restore original quality
4. Quantify the improvement achieved

---

## Phase 1: Understanding the Problem

### Initial Questions

**Q1: What do we know?**
- We have an EMNIST dataset that has been altered
- The alterations are unknown (could be noise, missing data, value shifts, etc.)
- We don't have labels indicating which samples are corrupted
- We need unsupervised methods

**Q2: What types of corruption are possible?**
- **Additive noise:** Gaussian, salt-and-pepper, uniform
- **Multiplicative noise:** Speckle noise
- **Missing data:** Pixel dropout, occlusions
- **Value corruption:** Scaling, shifting, clipping
- **Spatial corruption:** Blurring, distortion
- **Label corruption:** (less relevant for unsupervised task)

**Q3: How can we detect corruption without labels?**
- Assumption: Corrupted samples are "different" from normal ones
- Approaches:
  - Statistical outliers
  - Reconstruction-based (autoencoders)
  - Density-based (isolation forest)
  - Distance-based (k-NN)

---

## Phase 2: Data Exploration Strategy

### Step 1: Visual Inspection

**Why:** Human intuition can quickly identify obvious issues

**What to look for:**
- Unusual brightness/darkness
- Visible noise patterns
- Missing regions
- Artifacts

**Implementation:**
- Display random samples
- Look for patterns in "bad" images

### Step 2: Statistical Analysis

**Why:** Quantify what we see visually

**Metrics to compute:**
- Per-image: mean, std, min, max, entropy
- Global: distribution of pixel values
- Spatial: mean image, variance image

**What this reveals:**
- Value range issues (negative values, values > 1)
- Distribution shifts
- Spatial patterns in corruption

### Step 3: Distribution Analysis

**Why:** Understand how corruption affects data distribution

**Visualizations:**
- Histograms of pixel values
- Histograms of per-image statistics
- Scatter plots of mean vs. std

**What this reveals:**
- Outliers in feature space
- Multimodal distributions (indicating multiple corruption types)
- Correlation between features

### Step 4: Outlier Detection

**Why:** Identify most severely corrupted samples

**Method:**
- Compute z-scores for per-image statistics
- Flag samples beyond threshold (e.g., 3σ)

**What this reveals:**
- Samples that are clearly anomalous
- Percentage of dataset affected
- Whether corruption is uniform or concentrated

---

## Phase 3: Anomaly Detection Strategy

### Why Multiple Techniques?

**Rationale:**
1. **No single method is perfect:** Each has blind spots
2. **Different corruption types:** May require different detection methods
3. **Consensus is stronger:** Samples flagged by multiple methods are more likely truly anomalous
4. **Learning opportunity:** Compare and contrast approaches

### Technique 1: Convolutional Autoencoder

#### Intuition
- Normal samples lie on a low-dimensional manifold
- Autoencoder learns this manifold
- Corrupted samples are off-manifold → high reconstruction error

#### Why Convolutional?
- Images have spatial structure
- Convolutional layers preserve locality
- Better than fully-connected for images

#### Architecture Choices

**Encoder depth:** 3 layers
- **Rationale:** EMNIST images are 28×28, relatively simple
- Deeper would risk overfitting
- Shallower might miss important features

**Latent dimension:** 64
- **Rationale:** Balance between compression and information retention
- Too small: Loses information
- Too large: Doesn't compress enough, may memorize noise

**Activation:** ReLU
- **Rationale:** Standard choice, works well
- Prevents vanishing gradients
- Non-linear representation

**Output activation:** Sigmoid
- **Rationale:** Output should be in [0, 1] like input
- Matches pixel value range

#### Training Strategy

**Loss function:** MSE
- **Rationale:** Measures reconstruction quality
- Differentiable, easy to optimize
- Penalizes large errors more than small ones

**Epochs:** 30-50
- **Rationale:** Enough to converge, not too long
- Monitor loss curve to avoid overfitting

**Batch size:** 128
- **Rationale:** Balance between speed and stability
- Larger batches = more stable gradients
- Smaller batches = more updates per epoch

#### Anomaly Scoring

**Metric:** Per-sample MSE
- **Rationale:** Directly measures reconstruction quality
- High MSE = poor reconstruction = likely anomaly

**Threshold:** 90th percentile of training errors
- **Rationale:** Assumes ~10% contamination
- Can be adjusted based on domain knowledge

#### Strengths
- Captures complex patterns
- Provides reconstruction for recovery
- End-to-end learnable

#### Weaknesses
- Requires training time
- May learn to reconstruct noise if present in training data
- Black box (less interpretable)

---

### Technique 2: Isolation Forest

#### Intuition
- Anomalies are "few and different"
- Easier to isolate than normal points
- Shorter path length in isolation trees

#### Why Isolation Forest?
- Designed specifically for anomaly detection
- Efficient in high dimensions
- No assumptions about data distribution

#### Preprocessing

**PCA dimensionality reduction:**
- **Why:** Raw images are 784-dimensional (28×28)
- **Benefit:** Reduces noise, speeds up computation
- **Components:** 50 (preserves ~80-90% variance)
- **Trade-off:** May lose some information

**Standardization:**
- **Why:** Features have different scales
- **Benefit:** Prevents dominance by high-variance features
- **Method:** Z-score normalization

#### Hyperparameters

**n_estimators:** 100
- **Rationale:** More trees = more stable
- Diminishing returns beyond 100
- Computational cost increases linearly

**contamination:** 0.1
- **Rationale:** Assume 10% of data is anomalous
- Can be tuned based on domain knowledge
- Affects threshold for classification

#### Anomaly Scoring

**Metric:** Average path length
- **Rationale:** Anomalies have shorter paths
- Normalized to [0, 1] range
- Lower score = more anomalous

#### Strengths
- Fast training and inference
- Works well with PCA features
- Interpretable scores

#### Weaknesses
- Fixed contamination assumption
- May miss subtle anomalies
- PCA may lose important information

---

### Technique 3: Statistical Anomaly Detection

#### Intuition
- Normal images have similar statistics
- Corrupted images have unusual statistics
- Simple but effective baseline

#### Features Used

**Per-image mean:**
- **Why:** Measures overall brightness
- **Corruption signal:** Noise, value shifts affect mean

**Per-image std:**
- **Why:** Measures contrast/variability
- **Corruption signal:** Noise increases std

#### Method

1. Compute statistics on training set
2. Establish reference (mean of means, mean of stds)
3. Compute deviation for test samples
4. Flag samples beyond threshold

#### Threshold Selection

**Percentile-based:** 95th percentile
- **Rationale:** Adaptive to data distribution
- Assumes 5% contamination
- Robust to outliers in training set

#### Strengths
- Very fast (no training)
- Interpretable
- Good for distribution-based corruption

#### Weaknesses
- Only captures simple statistics
- May miss complex patterns
- Sensitive to threshold choice

---

### Comparison and Consensus

#### Why Compare?

**Different methods detect different anomalies:**
- Autoencoder: Reconstruction-based
- Isolation Forest: Density-based
- Statistical: Distribution-based

**Consensus detection:**
- Samples flagged by multiple methods are more reliable
- Reduces false positives
- Provides confidence measure

#### Analysis

**Overlap metrics:**
- Pairwise overlap (e.g., AE ∩ IF)
- Three-way overlap (AE ∩ IF ∩ Stat)
- Unique detections per method

**Interpretation:**
- High overlap: Methods agree, strong signal
- Low overlap: Different corruption types or method biases
- Unique detections: Method-specific sensitivity

---

## Phase 4: Dataset Recovery Strategy

### Recovery Philosophy

**Goal:** Restore images to original quality

**Challenges:**
- Don't know exact corruption type
- May have multiple corruption types
- Need to balance denoising vs. detail preservation

**Approach:** Try multiple methods, compare results

---

### Method 1: Classical Denoising Filters

#### Why Start Here?

**Rationale:**
- Well-studied, proven techniques
- Fast, no training required
- Interpretable
- Good baseline

#### Filter Selection

**Median Filter:**
- **Best for:** Salt-and-pepper noise
- **How it works:** Replaces pixel with median of neighborhood
- **Strength:** Preserves edges while removing outliers
- **Weakness:** Can blur fine details

**Gaussian Filter:**
- **Best for:** Gaussian noise
- **How it works:** Weighted average with Gaussian kernel
- **Strength:** Smooth, natural-looking results
- **Weakness:** Blurs edges

**Bilateral Filter:**
- **Best for:** Edge-preserving denoising
- **How it works:** Considers both spatial and intensity similarity
- **Strength:** Preserves edges while smoothing
- **Weakness:** Slower than other filters

**Non-Local Means:**
- **Best for:** Complex noise patterns
- **How it works:** Uses patch-based similarity across entire image
- **Strength:** Very effective denoising
- **Weakness:** Computationally expensive

#### Observations

**What we tried:**
- Applied each filter to test set
- Compared visual quality
- Measured quantitative metrics

**What we learned:**
- No single filter is best for all cases
- Bilateral filter provides good balance
- Aggressive filtering loses details

---

### Method 2: Autoencoder Reconstruction

#### Intuition
- Autoencoder learned "clean" data manifold during training
- Passing corrupted image through autoencoder projects it back to manifold
- Output is denoised version

#### Why This Works

**Bottleneck effect:**
- Forces compression to essential features
- Noise doesn't fit in bottleneck
- Reconstruction omits noise

**Learned prior:**
- Network learned what EMNIST digits look like
- Reconstructs based on this prior
- Hallucination risk if prior is wrong

#### Implementation

**Model:** Use trained Conv Autoencoder from Part 2
- Already learned normal data representation
- No additional training needed

**Process:**
1. Pass corrupted image through encoder
2. Latent representation (64-dim)
3. Pass through decoder
4. Output is reconstructed (denoised) image

#### Strengths
- Learns corruption-specific patterns
- Can handle complex corruptions
- Smooth, natural-looking results

#### Weaknesses
- Quality depends on training data
- May introduce artifacts
- Can lose fine details
- Computationally expensive

---

### Method 3: PCA Reconstruction

#### Intuition
- Principal components capture main variations
- Noise is random, doesn't align with principal components
- Reconstructing with top components removes noise

#### How It Works

1. **Fit PCA on training data:**
   - Compute principal components
   - Keep top N components (e.g., 100)

2. **Transform test data:**
   - Project to PC space
   - Discard low-variance components

3. **Inverse transform:**
   - Reconstruct from reduced representation
   - Noise in discarded components is removed

#### Component Selection

**N = 100:**
- **Rationale:** Captures ~80-90% of variance
- Too few: Loses important information
- Too many: Keeps noise

**Trade-off:**
- More components = better reconstruction of details
- Fewer components = more noise removal

#### Strengths
- Fast (linear algebra)
- Interpretable (variance explained)
- Good for random noise

#### Weaknesses
- Linear method (limited expressiveness)
- May lose fine details
- Requires choosing N

---

### Method 4: Hybrid Pipeline

#### Motivation

**Observation:** Different methods excel at different things

**Idea:** Combine methods sequentially

**Hypothesis:** Each stage addresses different corruption types

#### Pipeline Design

**Stage 1: Pixel Value Correction**
- **What:** Clip to [0, 1], normalize
- **Why:** Fix out-of-range values
- **When:** First, before other processing

**Stage 2: Denoising**
- **What:** Bilateral filter
- **Why:** Remove high-frequency noise
- **When:** After value correction

**Stage 3: PCA Reconstruction**
- **What:** Project to top 100 PCs
- **Why:** Remove noise in low-variance directions
- **When:** After denoising

**Stage 4: Autoencoder Reconstruction**
- **What:** Pass through trained autoencoder
- **Why:** Map to learned clean manifold
- **When:** After PCA

**Stage 5: Final Normalization**
- **What:** Ensure [0, 1] range
- **Why:** Cleanup any artifacts
- **When:** Last step

#### Rationale for Order

**Why this sequence?**
1. Value correction first: Prevents issues in later stages
2. Denoising before PCA: Helps PCA focus on signal
3. PCA before AE: Reduces noise for autoencoder
4. AE last: Final refinement using learned prior
5. Normalization: Cleanup

#### Expected Behavior

**Progressive refinement:**
- Each stage improves quality slightly
- Cumulative effect is significant
- Robust to any single stage failing

#### Strengths
- Combines strengths of multiple methods
- More robust than single method
- Often achieves best quality

#### Weaknesses
- Computationally expensive (sum of all methods)
- More complex to tune
- Risk of over-processing

---

### Method 5: Outlier Removal

#### Different Philosophy

**Goal:** Not to fix, but to remove unfixable samples

**Use case:**
- Some samples are too corrupted to recover
- Better to remove than include poor quality
- Trade dataset size for quality

#### Method

**Criterion:** Reconstruction error
- Compute autoencoder reconstruction error
- Set threshold (e.g., 90th percentile)
- Remove samples above threshold

**Alternative criteria:**
- Anomaly score from Isolation Forest
- Statistical deviation
- Consensus of multiple methods

#### When to Use

**Appropriate:**
- Creating a clean subset for training
- Quality is more important than quantity
- Downstream task is sensitive to noise

**Not appropriate:**
- Need to preserve all samples
- Corruption is uniform across dataset
- Recovery methods work well

---

## Phase 5: Evaluation Strategy

### Why Evaluation Matters

**Goals:**
1. Quantify improvement
2. Compare methods objectively
3. Identify best approach for this dataset
4. Understand trade-offs

### Evaluation Scenarios

**Scenario 1: Original images available**
- **Best case:** Can compute true reconstruction error
- **Metrics:** MSE, PSNR, SSIM, correlation
- **Interpretation:** Direct measure of recovery quality

**Scenario 2: Original images not available**
- **Realistic case:** Only have corrupted data
- **Metrics:** Visual quality, consistency, distribution similarity
- **Interpretation:** Indirect quality measures

### Metrics Explained

#### Reconstruction Quality Metrics

**MSE (Mean Squared Error):**
- **Formula:** Mean of (original - reconstructed)²
- **Range:** [0, ∞), lower is better
- **Interpretation:** Average pixel-level error
- **Strength:** Simple, widely used
- **Weakness:** Doesn't capture perceptual quality

**PSNR (Peak Signal-to-Noise Ratio):**
- **Formula:** 20 × log₁₀(MAX / √MSE)
- **Range:** [0, ∞), higher is better
- **Interpretation:** Signal quality in dB
- **Strength:** Standard in image processing
- **Weakness:** Still pixel-based, not perceptual

**SSIM (Structural Similarity Index):**
- **Formula:** Considers luminance, contrast, structure
- **Range:** [-1, 1], higher is better
- **Interpretation:** Perceptual similarity
- **Strength:** Better matches human perception
- **Weakness:** More complex to compute

**Correlation:**
- **Formula:** Pearson correlation coefficient
- **Range:** [-1, 1], higher is better
- **Interpretation:** Linear relationship
- **Strength:** Simple, interpretable
- **Weakness:** Only captures linear relationships

#### Distribution Metrics

**Wasserstein Distance:**
- **What:** Earth Mover's Distance between distributions
- **Why:** Measures distribution similarity
- **Interpretation:** Cost to transform one distribution to another
- **Use case:** Compare recovered vs. original distribution

**KL Divergence:**
- **What:** Kullback-Leibler divergence
- **Why:** Information-theoretic measure
- **Interpretation:** Information lost when approximating one distribution with another
- **Use case:** Asymmetric distribution comparison

**JS Divergence:**
- **What:** Jensen-Shannon divergence
- **Why:** Symmetric version of KL
- **Interpretation:** Similarity between distributions
- **Use case:** Symmetric distribution comparison

### Comparison Strategy

**Within-method:**
- Track improvement across pipeline stages
- Identify which stages contribute most

**Between-methods:**
- Compare final results of different methods
- Identify best method for this dataset

**Consensus:**
- Combine multiple metrics
- No single metric tells full story
- Look for consistency across metrics

---

## Phase 6: Insights and Learnings

### What We Learned About the Corruption

**From exploration:**
- Multiple corruption types present
- Varying severity across samples
- Both random and systematic patterns

**From anomaly detection:**
- ~10-20% of samples significantly corrupted
- Different methods detect different subsets
- Consensus samples are most severely corrupted

**From recovery:**
- Simple filters help but insufficient
- Learning-based methods more effective
- Hybrid approach achieves best results

### What Worked Well

**Autoencoder approach:**
- Effective for learned corruption patterns
- Provides both detection and recovery
- Smooth, natural results

**Hybrid pipeline:**
- Best overall quality
- Robust to various corruption types
- Progressive refinement effective

**Multiple perspectives:**
- Different methods provide different insights
- Consensus detection more reliable
- Comprehensive evaluation reveals trade-offs

### What Could Be Improved

**Autoencoder limitations:**
- May overfit to training data
- Can introduce artifacts
- Computationally expensive

**PCA limitations:**
- Linear method, limited expressiveness
- Loses fine details
- Component selection is critical

**Evaluation challenges:**
- Without ground truth, hard to measure true quality
- Perceptual quality vs. metrics mismatch
- Need human evaluation for final assessment

### Alternative Approaches Not Tried

**Why not tried:**
- Time constraints
- Complexity
- Diminishing returns

**Could explore:**

1. **Variational Autoencoder (VAE):**
   - Probabilistic latent space
   - Better generalization
   - Uncertainty quantification

2. **Denoising Autoencoder:**
   - Explicitly trained on noisy→clean pairs
   - More robust to noise
   - Requires synthetic noise matching real corruption

3. **GAN-based recovery:**
   - More realistic reconstructions
   - Adversarial training
   - Risk of hallucination

4. **Diffusion models:**
   - State-of-the-art image generation
   - Iterative refinement
   - Very computationally expensive

5. **Self-supervised methods:**
   - Noise2Noise, Noise2Self
   - Learn from corrupted data only
   - No clean data required

6. **Ensemble methods:**
   - Combine multiple model predictions
   - More robust
   - Computational cost multiplies

---

## Conclusion

### Key Takeaways

1. **Problem understanding is crucial:**
   - Thorough exploration guides method selection
   - Visualization reveals patterns statistics miss
   - Domain knowledge helps interpret results

2. **No single best method:**
   - Each technique has strengths and weaknesses
   - Best method depends on corruption type
   - Hybrid approaches often work best

3. **Multiple perspectives valuable:**
   - Different methods detect different anomalies
   - Consensus is more reliable
   - Comprehensive evaluation essential

4. **Trade-offs everywhere:**
   - Quality vs. speed
   - Complexity vs. interpretability
   - Generalization vs. specialization

### Practical Recommendations

**For this dataset:**
1. Use hybrid pipeline for best quality
2. Use autoencoder for good balance
3. Use bilateral filter for fast baseline

**For anomaly detection:**
1. Start with autoencoder reconstruction error
2. Validate with Isolation Forest
3. Use consensus for high-confidence detection

**For evaluation:**
1. Use multiple metrics
2. Visual inspection is important
3. Consider downstream task requirements

### Final Thoughts

This project demonstrates that unsupervised anomaly detection and recovery is feasible but challenging. Success requires:
- Understanding the data
- Trying multiple approaches
- Careful evaluation
- Iterative refinement

The methods presented provide a solid foundation, but there's always room for improvement through more sophisticated techniques, better tuning, or domain-specific adaptations.

