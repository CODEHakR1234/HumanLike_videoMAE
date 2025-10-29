# Experimental Guide

Complete guide for running experiments with ST-Focus module.

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Training Experiments](#training-experiments)
- [Evaluation & Analysis](#evaluation--analysis)
- [Ablation Studies](#ablation-studies)
- [Large-Scale Experiments](#large-scale-experiments)
- [Reproducing Results](#reproducing-results)

---

## 🚀 Quick Start

### Step 1: Setup Environment

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Download Sample Data

```bash
# Download sample videos (~100MB)
python download_sample_video.py

# Verify download
ls -lh sample_videos/
# Expected: walking.mp4, sports.mp4
```

### Step 3: Run Basic Demo

```bash
# Quick demo (30 seconds)
python demo_real_video.py

# Check output
open output_demo.png
```

**Expected output:**
- 4×4 grid showing all 16 frames
- Spatial focus, temporal focus, combined importance
- Visual confirmation that ST-Focus works

---

## 🔬 Training Experiments

### Experiment 1: Baseline (ResNet Autoencoder)

**Objective**: Train a ResNet-style autoencoder for spatial focus.

```bash
# Download experiment videos (~1GB)
python download_sample_video.py  # Already includes some
# Or manually download more to experiment_videos/

# Train baseline model
python train_full_learnable.py
```

**Configuration:**
- Architecture: ResNet-style encoder-decoder
- Bottleneck: 56×56 (4x downsampling)
- Channels: 32 base channels
- Training frames: ~2,304 (from 9 videos, 256 frames each)
- Epochs: 20
- Learning rate: 1e-3
- Loss: MSE reconstruction loss

**Output:**
- Model: `checkpoints/full_learnable_model.pth`
- Training log: Loss per epoch, correlation scores

**Expected results:**
```
Epoch 5  - Loss: 0.0250, Correlation: 0.45
Epoch 10 - Loss: 0.0180, Correlation: 0.52
Epoch 15 - Loss: 0.0150, Correlation: 0.55
Epoch 20 - Loss: 0.0135, Correlation: 0.57
```

**Time estimate**: ~15-30 minutes (CPU), ~5 minutes (GPU)

---

### Experiment 2: U-Net with Skip Connections

**Objective**: Improve spatial alignment and color reconstruction using U-Net.

```bash
# Train U-Net model
python train_unet_learnable.py
```

**Configuration:**
- Architecture: U-Net with skip connections
- Bottleneck: 28×28 (8x downsampling, deeper than baseline)
- Channels: 32 base channels, up to 128 in bottleneck
- Skip connections: 3 levels
- Training frames: ~2,304 (same as baseline)
- Epochs: 20
- Learning rate: 1e-3

**Output:**
- Model: `checkpoints/unet_spatial_focus.pth`
- Training progress with real-time batch updates

**Expected improvements over baseline:**
```
✅ Better edge correlation (+5-10%)
✅ Better color alignment (lower RGB channel MSE)
✅ Better spatial detail preservation
✅ More parameters but better quality
```

**Time estimate**: ~20-40 minutes (CPU), ~8 minutes (GPU)

---

### Training Progress Monitoring

Both training scripts show real-time progress:

```
📊 Epoch 1/20 시작...
   Epoch 1 - Batch 10/144, Loss: 0.045074
   Epoch 1 - Batch 20/144, Loss: 0.030140
   Epoch 1 - Batch 30/144, Loss: 0.027934
   ...
   ✅ Epoch 1 완료 - 평균 Loss: 0.025432

📈 평가 중...
   평가 (Frame 55):
   Baseline  - Corr: 0.4126, Δ: 0.0380
   U-Net     - Corr: 0.5762, Δ: 0.0616
   개선: +39.7%
```

To interrupt training safely: Press `Ctrl+C`

---

## 📊 Evaluation & Analysis

### Visual Comparison: Multiple Frames

Compare baseline vs. trained model across multiple frames:

```bash
# Baseline model
python visualize_multiple_frames.py \
    --video sample_videos/walking.mp4\
    --model checkpoints/full_learnable_model.pth \
    --frames 0 5 10 15

# U-Net model
python visualize_multiple_frames.py \
    --video sample_videos/walking.mp4\
    --model checkpoints/unet_spatial_focus.pth \
    --frames 0 5 10 15

# Compare on different video
python visualize_multiple_frames.py \
    --video experiment_videos/07_volkswagen.mp4 \
    --model checkpoints/unet_spatial_focus.pth \
    --frames 5 15 25 35 45 55
```

**Output**: `output_multiple_frames_comparison.png`
- Shows: Original, Edge GT, Baseline Delta/Focus, Learnable Delta/Focus
- For each specified frame
- Statistics table at the bottom

---

### Statistical Analysis: Delta Distribution

Analyze prediction error statistics:

```bash
python analyze_delta_distribution.py \
    --video sample_videos/walking.mp4 \
    --model checkpoints/unet_spatial_focus.pth \
    --frame 10
```

**Output**: `output_delta_analysis.png`

Shows:
1. **Delta heatmaps**: Baseline vs. Learnable
2. **Focus maps**: Spatial attention visualization
3. **Histograms**: Delta distribution comparison
4. **Statistics**:
   - Mean, Std, Min, Max
   - Edge region vs. Background region
   - Correlation with Sobel edges

**Key metric to look for:**
```
Edge-Background Delta Ratio:
  Baseline:  1.09x (edge slightly higher)
  Learnable: 1.22x (edge significantly higher) ✅
  
→ Learnable model is more selective!
```

---

## 🔍 Ablation Studies

### Ablation 1: Architecture Comparison

Compare different architectures:

```bash
# 1. Baseline (bilinear downsampling + upsampling)
# No training needed - built into comparison scripts

# 2. Learnable downsampling only (fixed bilinear upsampling)
# Already done in train_full_learnable.py

# 3. Full learnable (both down + up, ResNet-style)
python train_full_learnable.py

# 4. U-Net (skip connections)
python train_unet_learnable.py

# Compare all
python visualize_multiple_frames.py --video sample_videos/walking.mp4 \
    --model checkpoints/unet_spatial_focus.pth --frames 0 5 10 15
```

**Expected rankings** (by edge correlation):
1. 🥇 U-Net (~0.58)
2. 🥈 Full Learnable ResNet (~0.57)
3. 🥉 Baseline Bilinear (~0.41)

---

### Ablation 2: Training Data Scale

Test with different amounts of training data:

**Modify `train_unet_learnable.py`:**

```python
# Small: 1 video, 256 frames
video_files = ['experiment_videos/07_volkswagen.mp4']

# Medium: 3 videos, ~768 frames
video_files = ['experiment_videos/07_volkswagen.mp4',
               'experiment_videos/08_what_car.mp4',
               'sample_videos/walking.mp4']

# Large: All 9 videos, ~2,304 frames (default)
video_files = sorted(glob.glob('experiment_videos/*.mp4'))
```

Run training and compare results.

**Expected trend**: More data → Better generalization

---

### Ablation 3: Hyperparameter Sensitivity

Test different `alpha` values (spatial focus sensitivity):

```python
# In st_focus.py or training scripts
model = UNetSpatialFocus(alpha=3.0)  # Less sensitive
model = UNetSpatialFocus(alpha=5.0)  # Default
model = UNetSpatialFocus(alpha=7.0)  # More sensitive

# Visualize impact
python visualize_focus.py  # Check generated focus maps
```

**Effect of alpha:**
- `alpha=3.0`: Softer focus, more gradual transitions
- `alpha=5.0`: Balanced (recommended)
- `alpha=7.0`: Sharper focus, binary-like masks

---

## 🏆 Large-Scale Experiments

### Download Research Datasets

For publication-quality experiments:

```bash
# UCF-101 (~6.5GB, 13,320 videos)
python download_datasets.py --dataset ucf101

# HMDB-51 (~2GB, 7,000 videos)
python download_datasets.py --dataset hmdb51

# Kinetics-400 (very large, ~250GB)
# See dataset_info.py for manual download instructions
```

**Dataset info:**

```python
# View dataset metadata
python -c "from dataset_info import DATASETS; import json; print(json.dumps(DATASETS['ucf101'], indent=2))"
```

---

### Large-Scale Training

Modify training scripts for large datasets:

```python
# In train_unet_learnable.py

# Change data loading
video_files = sorted(glob.glob('datasets/ucf101/videos/**/*.avi', recursive=True))

# Increase epochs for larger data
num_epochs = 50

# Use data augmentation (optional)
# Add in DataLoader or preprocessing
```

Run training:

```bash
# This will take several hours
python train_unet_learnable.py

# Monitor with tensorboard (optional)
tensorboard --logdir logs/
```

---

### Benchmark Evaluation

Standard benchmarks for video action recognition:

```bash
# 1. Train on UCF-101
python train_unet_learnable.py  # with UCF-101 data

# 2. Evaluate on test split
# TODO: Add evaluation script for classification accuracy

# 3. Measure efficiency
# - FLOPs reduction
# - Inference time
# - GPU memory usage
```

**Metrics to report:**
- Top-1 Accuracy (action recognition)
- Top-5 Accuracy
- Edge Correlation (our metric)
- Compression Ratio (% of tokens kept)
- FLOPs savings
- Inference speedup

---

## 🔁 Reproducing Results

### Result 1: Basic ST-Focus Demo

**Claim**: ST-Focus successfully identifies spatial and temporal important regions.

**Reproduce:**
```bash
python demo_real_video.py
open output_demo.png
```

**Expected**: Visual confirmation that spatial focus highlights edges/contours, temporal focus highlights motion.

---

### Result 2: Learnable > Baseline

**Claim**: Learnable autoencoder improves edge correlation by ~40%.

**Reproduce:**
```bash
# Train model
python train_full_learnable.py

# Compare
python visualize_multiple_frames.py \
    --video sample_videos/walking.mp4\
    --model checkpoints/full_learnable_model.pth \
    --frames 0 5 10 15

# Check statistics table in output
```

**Expected**: Learnable Correlation > Baseline Correlation (~0.57 vs ~0.41)

---

### Result 3: U-Net > ResNet

**Claim**: U-Net with skip connections further improves spatial alignment.

**Reproduce:**
```bash
# Train U-Net
python train_unet_learnable.py

# Analyze delta distribution
python analyze_delta_distribution.py \
    --video sample_videos/walking.mp4 \
    --model checkpoints/unet_spatial_focus.pth

# Compare output statistics
```

**Expected**: 
- Lower RGB channel MSE
- Better color diversity preservation
- Slightly higher edge correlation

---

## 📝 Experimental Checklist

For a complete paper submission:

- [ ] **Basic functionality**
  - [ ] Demo runs successfully
  - [ ] Visualization generates correct outputs
  
- [ ] **Training experiments**
  - [ ] Baseline model trained
  - [ ] U-Net model trained
  - [ ] Training curves logged
  
- [ ] **Evaluation**
  - [ ] Edge correlation computed
  - [ ] Delta distribution analyzed
  - [ ] Visual comparisons generated
  
- [ ] **Ablation studies**
  - [ ] Architecture comparison
  - [ ] Data scale impact
  - [ ] Hyperparameter sensitivity
  
- [ ] **Large-scale experiments** (optional but recommended)
  - [ ] UCF-101 training
  - [ ] Benchmark evaluation
  - [ ] Efficiency analysis
  
- [ ] **Documentation**
  - [ ] Results summarized
  - [ ] Figures prepared
  - [ ] Tables formatted

---

## 🐛 Troubleshooting

### Issue: "No module named 'cv2'"

**Solution:**
```bash
pip install opencv-python
```

### Issue: Training is slow

**Solutions:**
- Use GPU: Check `torch.cuda.is_available()`
- Reduce batch size: Modify `batch_size=16` → `batch_size=8`
- Use fewer videos: Reduce training data
- Enable mixed precision training (advanced)

### Issue: Out of memory

**Solutions:**
- Reduce batch size: `batch_size=8` or `batch_size=4`
- Use fewer frames: `num_frames=128` instead of `256`
- Use CPU instead of GPU (slower but more memory)

### Issue: Poor correlation scores

**Possible causes:**
- Not enough training data
- Model underfitting (too few epochs)
- Hyperparameter not tuned (`alpha` value)
- Video content not representative

**Solutions:**
- Add more training videos
- Train for more epochs (e.g., 50)
- Try different `alpha` values (3.0-7.0)
- Use diverse video content

---

## 📊 Expected Timelines

| Task | CPU Time | GPU Time |
|------|----------|----------|
| Download sample videos | 2 min | - |
| Run basic demo | 30 sec | 10 sec |
| Train ResNet (20 epochs) | 15-30 min | 5 min |
| Train U-Net (20 epochs) | 20-40 min | 8 min |
| Multi-frame comparison | 1 min | 20 sec |
| Delta analysis | 30 sec | 10 sec |
| Download UCF-101 | 30 min | - |
| Train on UCF-101 (50 epochs) | 10-20 hours | 2-4 hours |

---

## ✅ Next Steps

After completing experiments:

1. **Analyze results**: Summarize findings in a results document
2. **Generate figures**: Use visualization outputs for paper figures
3. **Write paper**: Document methodology and results
4. **Prepare code release**: Clean up, add comments, write docs
5. **Submit**: Conference/journal submission

For questions or issues, open a GitHub issue or contact the authors.

---

**Happy Experimenting! 🚀**

