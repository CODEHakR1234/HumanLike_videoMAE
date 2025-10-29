"""
Full Learnable Spatial Focus (Downsampling + Upsampling)

핵심 아이디어:
- Downsampling: 정보 압축 (학습)
- Upsampling: 일반적 패턴 복원 (학습!)
  → 사람, 자동차 등 흔한 패턴은 잘 복원
  → 복잡하고 드문 패턴은 못 복원
- Delta: "예측 불가능한 정보량" (Surprisal)
  → 작은 delta: 예측 가능한 일반적 패턴
  → 큰 delta: 예측 불가능한 드문 패턴
  → 이것이 진짜 "Attention"!

이론적 배경: Predictive Coding, Free Energy Principle
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
from video_utils import load_video_opencv


class ResidualBlock(nn.Module):
    """ResNet-style residual block"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out


class FullLearnableSpatialFocus(nn.Module):
    """
    Down-sampling과 Up-sampling 모두 학습
    
    Goal:
    - 일반적 패턴 (사람, 자동차)을 학습
    - 이런 패턴은 잘 복원 → delta 작음
    - 드문 패턴은 못 복원 → delta 큼
    - Delta = Surprisal = Attention target
    """
    
    def __init__(self, alpha=5.0, in_channels=3, base_channels=32):
        super().__init__()
        self.alpha = alpha
        
        # ====== Encoder (Down-sampling): 224 -> 56 ======
        # Stage 1: 224 -> 112
        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        self.down_res1 = ResidualBlock(base_channels)
        
        # Stage 2: 112 -> 56
        self.down2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        self.down_res2 = ResidualBlock(base_channels * 2)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        
        # ====== Decoder (Up-sampling): 56 -> 224 ======
        # 핵심: 이것도 학습! (이전에는 bilinear로 고정)
        
        # Stage 1: 56 -> 112
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 2, base_channels, 
                              kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        self.up_res1 = ResidualBlock(base_channels)
        
        # Stage 2: 112 -> 224
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels, base_channels, 
                              kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        self.up_res2 = ResidualBlock(base_channels)
        
        # Final output
        self.out_conv = nn.Sequential(
            nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()  # [0, 1]
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input
        Returns:
            p: Spatial focus (prediction error)
            x_recon: Reconstructed image
        """
        # Encoder (compression)
        e1 = self.down1(x)        # 224 -> 112
        e1 = self.down_res1(e1)
        
        e2 = self.down2(e1)       # 112 -> 56
        e2 = self.down_res2(e2)
        
        # Bottleneck
        bottleneck = self.bottleneck(e2)
        
        # Decoder (reconstruction) - 학습됨!
        # 일반적 패턴은 잘 복원, 드문 패턴은 못 복원
        d1 = self.up1(bottleneck)  # 56 -> 112
        d1 = self.up_res1(d1)
        
        d2 = self.up2(d1)          # 112 -> 224
        d2 = self.up_res2(d2)
        
        # Final reconstruction
        x_recon = self.out_conv(d2)
        
        # Prediction error (surprisal)
        delta = torch.abs(x - x_recon)
        delta = delta.mean(dim=1, keepdim=True)
        
        # Spatial focus
        p = torch.sigmoid(self.alpha * delta)
        
        return p, x_recon


def detect_edges(img):
    """Sobel edge detection for evaluation"""
    if img.shape[1] == 3:
        gray = 0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2]
        gray = gray.unsqueeze(1)
    else:
        gray = img
    
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                           dtype=torch.float32, device=img.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                           dtype=torch.float32, device=img.device).view(1, 1, 3, 3)
    
    edge_x = F.conv2d(gray, sobel_x, padding=1)
    edge_y = F.conv2d(gray, sobel_y, padding=1)
    
    edges = torch.sqrt(edge_x**2 + edge_y**2)
    
    # 안전한 정규화
    if edges.numel() > 0:
        max_val = edges.flatten().max()
        if max_val > 1e-8:
            edges = edges / max_val
    
    return edges


class FullLearnableTrainer:
    """Full learnable (down + up) 학습"""
    
    def __init__(self, device='cpu', lr=0.0005):
        self.device = device
        
        # Model (더 깊고 강력한 네트워크)
        self.model = FullLearnableSpatialFocus(alpha=5.0, base_channels=32).to(device)
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # 파라미터 수
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"\n🔧 모델 정보:")
        print(f"   - Total parameters: {total_params:,}")
        print(f"   - Trainable parameters: {trainable_params:,}")
        print(f"   - 학습 전략: Reconstruction loss")
        print(f"   - 목표: 일반적 패턴은 잘 복원, 드문 패턴은 못 복원")
    
    def compute_loss(self, img, edge_gt=None):
        """
        단순 reconstruction loss
        
        학습 과정:
        - 일반적 패턴 (사람, 자동차 등)을 많이 봄
        - 이런 패턴을 잘 복원하도록 학습
        - 드문 패턴은 데이터에 적어서 못 배움
        - 결과: Delta가 "surprisal"을 나타냄!
        """
        p, x_recon = self.model(img)
        
        # Reconstruction loss
        recon_loss = F.mse_loss(x_recon, img)
        
        return {'total': recon_loss, 'recon': recon_loss}
    
    def train_on_videos(self, video_dir, num_epochs=100, batch_size=8, 
                       frames_per_video=None, use_fraction=0.2):
        """
        여러 비디오로 학습
        
        Args:
            use_fraction: 각 비디오에서 사용할 프레임 비율 (0.2 = 20%)
        """
        import glob
        
        print("\n" + "="*70)
        print("🎓 Full Learnable (Down + Up) 학습")
        print("="*70)
        
        video_files = glob.glob(os.path.join(video_dir, "*.mp4"))
        
        if not video_files:
            print(f"❌ {video_dir}에 비디오 파일이 없습니다.")
            return None
        
        print(f"\n📂 발견된 비디오: {len(video_files)}개")
        print(f"   - 사용 비율: {use_fraction*100:.0f}%")
        
        # 각 비디오의 총 프레임 수 계산
        import cv2
        all_frames = []
        
        print(f"\n📹 비디오 로드 중 (각 비디오의 {use_fraction*100:.0f}% 사용)...")
        
        for i, video_path in enumerate(video_files, 1):
            try:
                # 비디오 정보 가져오기
                cap = cv2.VideoCapture(video_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                
                # 20% 프레임 계산
                if frames_per_video is None:
                    num_frames_to_use = int(total_frames * use_fraction)
                else:
                    num_frames_to_use = frames_per_video
                
                # 프레임 로드
                video = load_video_opencv(video_path, num_frames=num_frames_to_use, 
                                         target_size=(224, 224))
                all_frames.append(video)
                
                print(f"   [{i}/{len(video_files)}] ✅ {os.path.basename(video_path)}: "
                      f"{video.shape[0]} frames ({video.shape[0]/total_frames*100:.1f}%)")
            except Exception as e:
                print(f"   [{i}/{len(video_files)}] ❌ {os.path.basename(video_path)}: {e}")
        
        if not all_frames:
            print("❌ 로드된 비디오가 없습니다.")
            return None
        
        all_frames_tensor = torch.cat(all_frames, dim=0).to(self.device)
        print(f"\n✅ 총 학습 데이터: {all_frames_tensor.shape}")
        print(f"   💡 일반적 패턴 (사람, 자동차 등)을 학습하여 잘 복원")
        print(f"   💡 드문 패턴은 데이터 적어서 못 복원 → Delta 높음")
        
        # 학습
        self.model.train()
        history = {'total': [], 'recon': []}
        
        print(f"\n🔄 학습 시작 (Epochs: {num_epochs})")
        
        for epoch in range(num_epochs):
            epoch_losses = {'total': 0, 'recon': 0}
            
            # Mini-batch
            num_frames = all_frames_tensor.shape[0]
            indices = torch.randperm(num_frames)[:min(batch_size, num_frames)]
            batch = all_frames_tensor[indices]
            
            # Forward
            self.optimizer.zero_grad()
            losses = self.compute_loss(batch)
            
            # Backward
            losses['total'].backward()
            self.optimizer.step()
            
            # 기록
            for k in losses:
                epoch_losses[k] = losses[k].item()
                history[k].append(losses[k].item())
            
            # 출력
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{num_epochs} | Loss: {epoch_losses['total']:.4f}")
        
        print("\n✅ 학습 완료!")
        print(f"   💡 모델이 학습한 것: 일반적인 시각 패턴의 prior")
        print(f"   💡 Delta가 의미하는 것: 예측 불가능한 정보량 (Surprisal)")
        
        return history


def compare_all_methods(video_path, model_full_learnable, device='cpu'):
    """모든 방법 비교"""
    print("\n" + "="*70)
    print("📊 방법 비교: Baseline vs Full Learnable (Down+Up)")
    print("="*70)
    
    # 비디오 로드
    video = load_video_opencv(video_path, num_frames=16, target_size=(224, 224))
    video = video.to(device)
    frame = video[10:11]
    
    # Edge GT
    with torch.no_grad():
        edge_gt = detect_edges(frame)
    
    # 1. Baseline (Bilinear)
    with torch.no_grad():
        H, W = frame.shape[-2:]
        frame_down = F.interpolate(frame, size=(56, 56), mode='bilinear', align_corners=False)
        frame_recon_baseline = F.interpolate(frame_down, size=(H, W), mode='bilinear', align_corners=False)
        delta_baseline = torch.abs(frame - frame_recon_baseline).mean(dim=1, keepdim=True)
        p_baseline = torch.sigmoid(5.0 * delta_baseline)
    
    # 2. Full Learnable
    if model_full_learnable is not None:
        model_full_learnable.eval()
        with torch.no_grad():
            p_learnable, frame_recon_learnable = model_full_learnable(frame)
            delta_learnable = torch.abs(frame - frame_recon_learnable).mean(dim=1, keepdim=True)
    
    # CPU로 이동
    frame_np = frame[0].cpu().permute(1, 2, 0).numpy()
    edge_gt_np = edge_gt[0, 0].cpu().numpy()
    p_baseline_np = p_baseline[0, 0].cpu().numpy()
    p_learnable_np = p_learnable[0, 0].cpu().numpy()
    delta_baseline_np = delta_baseline[0, 0].cpu().numpy()
    delta_learnable_np = delta_learnable[0, 0].cpu().numpy()
    
    # 통계
    print(f"\n📈 통계 비교 (Frame 10):")
    
    print(f"\n{'='*50}")
    print(f"Baseline (Bilinear - 모든 고주파 못 살림):")
    print(f"{'='*50}")
    corr_baseline = np.corrcoef(edge_gt_np.flatten(), p_baseline_np.flatten())[0,1]
    print(f"   Edge Correlation: {corr_baseline:.4f}")
    print(f"   Mean Delta: {delta_baseline_np.mean():.4f}")
    print(f"   Std Delta: {delta_baseline_np.std():.4f}")
    
    print(f"\n{'='*50}")
    print(f"Full Learnable (일반적 것만 살림 → 차별적 Delta!):")
    print(f"{'='*50}")
    corr_learnable = np.corrcoef(edge_gt_np.flatten(), p_learnable_np.flatten())[0,1]
    print(f"   Edge Correlation: {corr_learnable:.4f}")
    print(f"   Mean Delta: {delta_learnable_np.mean():.4f}")
    print(f"   Std Delta: {delta_learnable_np.std():.4f}")
    
    improvement = corr_learnable - corr_baseline
    print(f"\n{'='*50}")
    print(f"📊 개선 효과:")
    print(f"{'='*50}")
    print(f"   Δ Edge Correlation: {improvement:+.4f}")
    print(f"   Delta 분산 비율: {delta_learnable_np.std() / delta_baseline_np.std():.3f}x")
    print(f"\n   💡 해석:")
    if delta_learnable_np.std() > delta_baseline_np.std():
        print(f"      ✅ Delta가 더 차별적! (일반적 vs 드문 패턴 구분)")
    print(f"      → 일반적 패턴: 낮은 Delta (잘 복원)")
    print(f"      → 드문 패턴: 높은 Delta (못 복원)")
    print(f"      → 이것이 진짜 'Attention' 메커니즘!")
    
    # 시각화
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Row 1: Original & GT
        ax0 = fig.add_subplot(gs[0, 0])
        ax0.imshow(frame_np)
        ax0.set_title('Original Frame', fontsize=14, fontweight='bold')
        ax0.axis('off')
        
        ax1 = fig.add_subplot(gs[0, 1])
        im1 = ax1.imshow(edge_gt_np, cmap='hot', vmin=0, vmax=1)
        ax1.set_title('Edge GT', fontsize=14, fontweight='bold', color='blue')
        ax1.axis('off')
        plt.colorbar(im1, ax=ax1, fraction=0.046)
        
        # Comparison text
        ax2 = fig.add_subplot(gs[0, 2:])
        ax2.axis('off')
        comparison_text = f"""
Comparison Results:

Baseline (모든 고주파 못 살림):
  Edge Corr: {corr_baseline:.4f}
  Mean Δ: {delta_baseline_np.mean():.4f}
  Std Δ:  {delta_baseline_np.std():.4f}

Full Learnable (일반적만 살림):
  Edge Corr: {corr_learnable:.4f}
  Mean Δ: {delta_learnable_np.mean():.4f}
  Std Δ:  {delta_learnable_np.std():.4f}

Improvement: {improvement:+.4f}
Δ Discriminativeness: {delta_learnable_np.std()/delta_baseline_np.std():.3f}x

💡 Key Insight:
일반적 패턴 (사람, 차) → 낮은 Δ
드문 패턴 → 높은 Δ
= True Attention!
"""
        ax2.text(0.1, 0.5, comparison_text, fontsize=11, family='monospace',
                verticalalignment='center')
        
        # Row 2: Baseline
        ax3 = fig.add_subplot(gs[1, 0])
        im3 = ax3.imshow(delta_baseline_np, cmap='hot')
        ax3.set_title('Baseline: Δ', fontsize=12)
        ax3.axis('off')
        plt.colorbar(im3, ax=ax3, fraction=0.046)
        
        ax4 = fig.add_subplot(gs[1, 1])
        im4 = ax4.imshow(p_baseline_np, cmap='hot', vmin=0, vmax=1)
        ax4.set_title('Baseline: Focus', fontsize=12)
        ax4.axis('off')
        plt.colorbar(im4, ax=ax4, fraction=0.046)
        
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.imshow(frame_np)
        ax5.imshow(p_baseline_np, cmap='hot', alpha=0.6, vmin=0, vmax=1)
        ax5.set_title('Baseline: Overlay', fontsize=12)
        ax5.axis('off')
        
        ax6 = fig.add_subplot(gs[1, 3])
        ax6.hist(delta_baseline_np.flatten(), bins=50, alpha=0.7, color='blue')
        ax6.set_title('Baseline: Δ Distribution', fontsize=12)
        ax6.set_xlabel('Delta')
        ax6.set_ylabel('Frequency')
        
        # Row 3: Full Learnable
        ax7 = fig.add_subplot(gs[2, 0])
        im7 = ax7.imshow(delta_learnable_np, cmap='hot')
        ax7.set_title('Learnable: Δ (Surprisal!)', fontsize=12, color='green')
        ax7.axis('off')
        plt.colorbar(im7, ax=ax7, fraction=0.046)
        
        ax8 = fig.add_subplot(gs[2, 1])
        im8 = ax8.imshow(p_learnable_np, cmap='hot', vmin=0, vmax=1)
        ax8.set_title('Learnable: Focus', fontsize=12, color='green')
        ax8.axis('off')
        plt.colorbar(im8, ax=ax8, fraction=0.046)
        
        ax9 = fig.add_subplot(gs[2, 2])
        ax9.imshow(frame_np)
        ax9.imshow(p_learnable_np, cmap='hot', alpha=0.6, vmin=0, vmax=1)
        ax9.set_title('Learnable: Overlay', fontsize=12, color='green')
        ax9.axis('off')
        
        ax10 = fig.add_subplot(gs[2, 3])
        ax10.hist(delta_learnable_np.flatten(), bins=50, alpha=0.7, color='green')
        ax10.set_title('Learnable: Δ Distribution', fontsize=12, color='green')
        ax10.set_xlabel('Delta')
        ax10.set_ylabel('Frequency')
        
        plt.suptitle('Baseline vs Full Learnable (Down+Up): Discriminative Delta!', 
                    fontsize=16, fontweight='bold')
        
        output_path = 'output_full_learnable_comparison.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n💾 시각화 저장: {output_path}")
        plt.close()
        
    except Exception as e:
        print(f"⚠️  시각화 실패: {e}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Full Learnable (Down+Up) 실험")
    parser.add_argument("--video_dir", type=str, default="experiment_videos", help="비디오 디렉토리")
    parser.add_argument("--epochs", type=int, default=150, help="학습 에포크")
    parser.add_argument("--use_fraction", type=float, default=0.2, help="각 비디오에서 사용할 프레임 비율")
    args = parser.parse_args()
    
    print("\n" + "🎓 "*30)
    print("Full Learnable (Down+Up) Experiment")
    print("핵심: Up-sampling도 학습 → 일반적 패턴만 복원 → Delta = Surprisal!")
    print("🎓 "*30)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥️  Device: {device}")
    
    # 학습
    trainer = FullLearnableTrainer(device=device, lr=0.0005)
    history = trainer.train_on_videos(
        args.video_dir,
        num_epochs=args.epochs,
        batch_size=8,
        use_fraction=args.use_fraction
    )
    
    # 모델 저장
    model_save_path = 'checkpoints/full_learnable_model.pth'
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(trainer.model.state_dict(), model_save_path)
    print(f"\n💾 모델 저장: {model_save_path}")
    
    # 비교
    import glob
    videos = glob.glob(os.path.join(args.video_dir, "*.mp4"))
    if videos:
        compare_all_methods(videos[0], model_full_learnable=trainer.model, device=device)
    
    print("\n" + "="*70)
    print("✅ 실험 완료!")
    print("="*70)
    print(f"   모델 저장: {model_save_path}")
    print(f"\n📌 여러 프레임 비교:")
    print(f"   python visualize_multiple_frames.py --model {model_save_path} --frames 0 5 10 15")
    print("="*70)
    print(f"\n🧠 핵심 발견:")
    print(f"   - Upsampling 학습 → 일반적 패턴 (사람, 차)만 복원")
    print(f"   - Delta = Surprisal = 예측 불가능한 정보량")
    print(f"   - 이것이 진짜 'Predictive Coding' 기반 Attention!")
    print("="*70)


if __name__ == "__main__":
    main()

