# Spatio-Temporal Focus Masking for Efficient Video Understanding

A novel attention mechanism for video transformers that identifies and focuses on important spatio-temporal regions, inspired by human visual perception and predictive coding principles.

## 🎯 Overview

**ST-Focus** (Spatio-Temporal Focus Masking) is a learnable attention module that:
- 🔍 Identifies important spatial regions using reconstruction-based prediction error
- ⏱️ Detects significant temporal moments via frame-to-frame changes
- 🎭 Combines both signals for comprehensive video understanding
- 🚀 Reduces computational cost by masking unimportant regions

## 📊 Key Features

### Spatial Focus (p)
- Uses a **learnable autoencoder** (ResNet or U-Net based)
- Learns to reconstruct "common patterns" well
- High reconstruction error → "surprisal" → high attention
- Based on predictive coding: unexpected = important

### Temporal Focus (q)
- Detects motion and scene changes
- Identifies key moments in video sequences
- Complements spatial attention

### Combined Importance
- Integrates spatial and temporal signals
- Provides comprehensive video understanding
- Enables efficient masking for transformers

## 🏗️ Architecture

```
Input Video (T, C, H, W)
    ↓
┌─────────────────────────────────────┐
│   Spatial Focus Module              │
│                                      │
│   Autoencoder (ResNet/U-Net)       │
│   ├─ Encoder: 224×224 → Bottleneck │
│   └─ Decoder: Bottleneck → 224×224 │
│                                      │
│   Δ = |Original - Reconstructed|   │
│   p = sigmoid(α × Δ)               │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│   Temporal Focus Module             │
│                                      │
│   x_focus = x ⊙ p                  │
│   Δ_t = |x_focus[t] - x_focus[t+1]| │
│   q = sigmoid(β × Δ_t)             │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│   Combined Importance               │
│                                      │
│   importance = p ⊙ q               │
│   masked_video = masking(x, importance) │
└─────────────────────────────────────┘
    ↓
VideoMAE / Transformer
```

## 📦 Installation

```bash
# Clone repository
git clone https://github.com/yourusername/HumanLike_videoMAE.git
cd HumanLike_videoMAE

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Download Sample Videos

```bash
python download_sample_video.py
```

### 2. Run Basic Demo

```bash
python demo_real_video.py
```

This will:
- Process `sample_videos/walking.mp4`
- Generate spatial focus, temporal focus, and combined importance
- Save visualization to `output_demo.png`

### 3. Visualize Focus Maps

```bash
python visualize_focus.py
```

## 🔬 Experiments

See [EXPERIMENTS.md](EXPERIMENTS.md) for detailed experimental procedures.

### Train Spatial Focus Module

#### Option 1: ResNet-style Autoencoder (Baseline)

```bash
python train_full_learnable.py
```

- **Architecture**: ResNet-style encoder-decoder
- **Training data**: 2,304 frames from 9 videos
- **Epochs**: 20
- **Output**: `checkpoints/full_learnable_model.pth`

#### Option 2: U-Net with Skip Connections (Improved)

```bash
python train_unet_learnable.py
```

- **Architecture**: U-Net with skip connections
- **Key improvement**: Better spatial alignment and color reconstruction
- **Training data**: Same as Option 1
- **Output**: `checkpoints/unet_spatial_focus.pth`

### Compare Models

```bash
# Compare across multiple frames
python visualize_multiple_frames.py \
    --video experiment_videos/07_volkswagen.mp4 \
    --model checkpoints/unet_spatial_focus.pth \
    --frames 5 15 25 35 45 55

# Analyze delta distribution
python analyze_delta_distribution.py \
    --video sample_videos/walking.mp4 \
    --model checkpoints/unet_spatial_focus.pth
```

## 📁 Project Structure

```
HumanLike_videoMAE/
├── README.md                          # Main documentation
├── EXPERIMENTS.md                     # Detailed experimental guide
├── requirements.txt                   # Python dependencies
│
├── st_focus.py                        # Core ST-Focus module
├── video_utils.py                     # Video I/O utilities
│
├── train_full_learnable.py           # Train ResNet autoencoder
├── train_unet_learnable.py           # Train U-Net autoencoder
│
├── demo_real_video.py                 # Basic demo
├── visualize_focus.py                 # Visualization demo
├── visualize_multiple_frames.py      # Multi-frame comparison
├── analyze_delta_distribution.py     # Statistical analysis
│
├── download_sample_video.py          # Download sample videos
├── download_datasets.py              # Download research datasets
├── dataset_info.py                   # Dataset metadata
│
├── sample_videos/                    # Sample videos (auto-downloaded)
├── experiment_videos/                # Large-scale experiment data
├── checkpoints/                      # Trained model weights
└── output_*.png                      # Generated visualizations
```

## 🎓 Method Details

### Predictive Coding Framework

Our approach is inspired by the **Free Energy Principle** and **Predictive Coding**:

1. **Learn a predictive model** (autoencoder) of "common" video patterns
2. **Compute prediction error** (surprisal) for each frame
3. **High error = unexpected = important** → deserves more attention
4. **Low error = predictable = less important** → can be masked

### Why Learnable Autoencoder?

- **Fixed downsampling** (e.g., bilinear) treats all patterns equally
- **Learnable downsampling** adapts to data distribution
  - Common patterns (people, cars, buildings) → reconstructed well → low Δ
  - Rare patterns (complex textures, reflections) → reconstructed poorly → high Δ
- This creates a **data-driven attention mechanism**

### ResNet vs U-Net

| Aspect | ResNet Autoencoder | U-Net |
|--------|-------------------|--------|
| Skip Connections | ❌ No | ✅ Yes |
| Spatial Accuracy | Moderate | High |
| Color Alignment | Moderate | High |
| Parameters | 500K | 1.2M |
| Training Speed | Fast | Moderate |
| Reconstruction Quality | Good | Better |

**Recommendation**: Use U-Net for better spatial alignment and detail preservation.

## 📊 Evaluation Metrics

### Edge Correlation
- Measure alignment with Sobel edge detection
- Higher correlation = better focus on boundaries

### Delta Distribution
- Analyze prediction error statistics
- Compare edge vs. background regions

### Reconstruction Quality
- MSE, SSIM, LPIPS
- Color diversity preservation

## 🤝 Integration with VideoMAE

```python
from st_focus import STFocusModule

# Initialize ST-Focus
st_focus = STFocusModule(
    alpha=5.0,           # Spatial focus sensitivity
    beta=3.0,            # Temporal focus sensitivity
    threshold_p=0.5,     # Spatial threshold
    threshold_q=0.5      # Temporal threshold
)

# Process video
video = load_video('path/to/video.mp4')  # (T, C, H, W)
importance, masked_video = st_focus(video)

# Feed to VideoMAE
videomae_output = videomae_model(masked_video)
```

## 🔮 Future Work

- [ ] **Semantic guidance**: Integrate semantic segmentation for object-aware attention
- [ ] **Optical flow**: Add motion information for better temporal focus
- [ ] **Multi-scale**: Hierarchical attention at different spatial scales
- [ ] **End-to-end training**: Joint training with VideoMAE
- [ ] **Efficiency benchmarks**: FLOPs, latency, and throughput analysis
- [ ] **Large-scale evaluation**: UCF-101, Kinetics-400, Something-Something V2

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{stfocus2024,
  title={Spatio-Temporal Focus Masking for Efficient Video Understanding},
  author={Your Name},
  booktitle={Conference},
  year={2024}
}
```

## 📄 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- **VideoMAE**: [https://github.com/MCG-NJU/VideoMAE](https://github.com/MCG-NJU/VideoMAE)
- **Sample Videos**: Big Buck Bunny, Elephant's Dream (Creative Commons)
- **Datasets**: UCF-101, HMDB-51, Kinetics-400

## 💬 Contact

For questions or collaborations:
- 📧 Email: your.email@institution.edu
- 🐛 Issues: [GitHub Issues](https://github.com/yourusername/HumanLike_videoMAE/issues)
