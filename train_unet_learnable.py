"""
U-Net 기반 Learnable Spatial Focus
- Skip connections로 공간 정보 보존
- 색상 정렬 개선
- 디테일 복원 향상
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import glob
from video_utils import load_video_opencv


class ResidualBlock(nn.Module):
    """ResNet-style residual block"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out


class UNetSpatialFocus(nn.Module):
    """
    U-Net 기반 Spatial Focus
    
    핵심 개선:
    - Skip connections로 고해상도 특징 전달
    - 공간적 정확도 향상
    - 색상 정렬 개선
    """
    
    def __init__(self, alpha=5.0, in_channels=3, base_channels=32):
        super().__init__()
        self.alpha = alpha
        
        # ====== Encoder (Down-sampling) ======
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
        
        # Stage 3: 56 -> 28 (더 깊게)
        self.down3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True)
        )
        self.down_res3 = ResidualBlock(base_channels * 4)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True)
        )
        
        # ====== Decoder (Up-sampling) with Skip Connections ======
        # Stage 1: 28 -> 56 + skip from down2
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 
                              kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        # Skip connection: concat(up1, down2) -> channels * 4
        self.up_conv1 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )
        self.up_res1 = ResidualBlock(base_channels * 2)
        
        # Stage 2: 56 -> 112 + skip from down1
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 2, base_channels, 
                              kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        # Skip connection: concat(up2, down1) -> channels * 2
        self.up_conv2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        self.up_res2 = ResidualBlock(base_channels)
        
        # Stage 3: 112 -> 224
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(base_channels, base_channels, 
                              kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        self.up_res3 = ResidualBlock(base_channels)
        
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
        # Encoder (compression) - 특징 저장
        e1 = self.down1(x)        # 224 -> 112, channels=32
        e1 = self.down_res1(e1)
        
        e2 = self.down2(e1)       # 112 -> 56, channels=64
        e2 = self.down_res2(e2)
        
        e3 = self.down3(e2)       # 56 -> 28, channels=128
        e3 = self.down_res3(e3)
        
        # Bottleneck
        bottleneck = self.bottleneck(e3)  # 28x28x128
        
        # Decoder (reconstruction) with Skip Connections
        # U-Net 핵심: Encoder의 고해상도 특징을 Decoder로 전달!
        
        # 28 -> 56
        d1 = self.up1(bottleneck)                    # 28 -> 56, channels=64
        d1 = torch.cat([d1, e2], dim=1)              # Skip: concat(64, 64) = 128
        d1 = self.up_conv1(d1)                       # 128 -> 64
        d1 = self.up_res1(d1)
        
        # 56 -> 112
        d2 = self.up2(d1)                            # 56 -> 112, channels=32
        d2 = torch.cat([d2, e1], dim=1)              # Skip: concat(32, 32) = 64
        d2 = self.up_conv2(d2)                       # 64 -> 32
        d2 = self.up_res2(d2)
        
        # 112 -> 224
        d3 = self.up3(d2)                            # 112 -> 224, channels=32
        d3 = self.up_res3(d3)
        
        # Final reconstruction
        x_recon = self.out_conv(d3)
        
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


class UNetTrainer:
    """U-Net 학습"""
    
    def __init__(self, model, device='cpu', lr=1e-3):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        
    def train_step(self, batch):
        """한 번의 학습 스텝"""
        self.model.train()
        
        images = batch.to(self.device)
        
        # Forward
        p, x_recon = self.model(images)
        
        # Loss: 단순 reconstruction MSE
        loss = F.mse_loss(x_recon, images)
        
        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def train_epoch(self, dataloader, epoch=0):
        """한 에폭 학습"""
        total_loss = 0.0
        num_batches = 0
        
        for i, batch in enumerate(dataloader):
            loss = self.train_step(batch)
            total_loss += loss
            num_batches += 1
            
            # 10 배치마다 진행률 출력
            if (i + 1) % 10 == 0:
                avg_loss_so_far = total_loss / num_batches
                print(f"   Epoch {epoch} - Batch {i+1}/{len(dataloader)}, Loss: {avg_loss_so_far:.6f}", flush=True)
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def evaluate(self, video_path, frame_idx=0):
        """평가"""
        self.model.eval()
        
        # 비디오 로드
        video = load_video_opencv(video_path, num_frames=frame_idx+5, target_size=(224, 224))
        frame = video[frame_idx:frame_idx+1].to(self.device)
        
        with torch.no_grad():
            # U-Net 복원
            p_unet, frame_recon_unet = self.model(frame)
            delta_unet = torch.abs(frame - frame_recon_unet).mean(dim=1, keepdim=True)
            
            # Baseline 비교
            H, W = frame.shape[-2:]
            frame_down = F.interpolate(frame, size=(56, 56), mode='bilinear', align_corners=False)
            frame_recon_base = F.interpolate(frame_down, size=(H, W), mode='bilinear', align_corners=False)
            delta_base = torch.abs(frame - frame_recon_base).mean(dim=1, keepdim=True)
            
            # Edge GT
            edge_gt = detect_edges(frame)
            
            # Correlation with edge
            p_unet_flat = p_unet.flatten()
            edge_flat = edge_gt.flatten()
            
            # Pearson correlation
            p_unet_mean = p_unet_flat.mean()
            edge_mean = edge_flat.mean()
            
            numerator = ((p_unet_flat - p_unet_mean) * (edge_flat - edge_mean)).sum()
            denominator = torch.sqrt(
                ((p_unet_flat - p_unet_mean)**2).sum() * 
                ((edge_flat - edge_mean)**2).sum()
            )
            
            corr_unet = numerator / (denominator + 1e-8)
            
            # Baseline correlation
            p_base = torch.sigmoid(5.0 * delta_base)
            p_base_flat = p_base.flatten()
            p_base_mean = p_base_flat.mean()
            
            numerator_base = ((p_base_flat - p_base_mean) * (edge_flat - edge_mean)).sum()
            denominator_base = torch.sqrt(
                ((p_base_flat - p_base_mean)**2).sum() * 
                ((edge_flat - edge_mean)**2).sum()
            )
            
            corr_base = numerator_base / (denominator_base + 1e-8)
        
        return {
            'corr_unet': corr_unet.item(),
            'corr_base': corr_base.item(),
            'delta_unet': delta_unet.mean().item(),
            'delta_base': delta_base.mean().item(),
        }


def main():
    print("\n" + "🏗️ "*30, flush=True)
    print("U-Net Spatial Focus Training", flush=True)
    print("🏗️ "*30, flush=True)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🖥️  Device: {device}", flush=True)
    
    # 모델 생성
    print(f"\n🔧 모델 생성: U-Net with Skip Connections", flush=True)
    model = UNetSpatialFocus(alpha=5.0, base_channels=32)
    
    # 파라미터 수 계산
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   총 파라미터: {total_params:,}", flush=True)
    print(f"   학습 가능: {trainable_params:,}", flush=True)
    
    # Trainer 생성
    trainer = UNetTrainer(model, device=device, lr=1e-3)
    
    # 데이터 로드
    print(f"\n📁 데이터 로드: experiment_videos/", flush=True)
    video_files = sorted(glob.glob('experiment_videos/*.mp4'))
    print(f"   비디오 개수: {len(video_files)}", flush=True)
    
    # 모든 비디오에서 프레임 로드
    all_frames = []
    for i, video_file in enumerate(video_files, 1):
        print(f"   [{i}/{len(video_files)}] 로드 중: {os.path.basename(video_file)}...", flush=True)
        # 각 비디오에서 20% 프레임 샘플링
        video = load_video_opencv(video_file, num_frames=256, target_size=(224, 224))
        all_frames.append(video)
        print(f"       ✅ {video.shape[0]} frames", flush=True)
    
    # 모든 프레임 합치기
    all_frames = torch.cat(all_frames, dim=0)
    print(f"\n📊 총 학습 프레임: {all_frames.shape[0]:,}", flush=True)
    
    # DataLoader 생성
    class FrameDataset(Dataset):
        def __init__(self, frames):
            self.frames = frames
        
        def __len__(self):
            return len(self.frames)
        
        def __getitem__(self, idx):
            return self.frames[idx]
    
    dataset = FrameDataset(all_frames)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)
    
    # 학습
    print(f"\n🚀 학습 시작...", flush=True)
    num_epochs = 20
    
    for epoch in range(1, num_epochs + 1):
        print(f"\n📊 Epoch {epoch}/{num_epochs} 시작...", flush=True)
        avg_loss = trainer.train_epoch(dataloader, epoch=epoch)
        
        print(f"   ✅ Epoch {epoch} 완료 - 평균 Loss: {avg_loss:.6f}", flush=True)
        
        # 주기적 평가
        if epoch % 5 == 0 or epoch == num_epochs:
            print(f"\n📈 평가 중...", flush=True)
            
            # Volkswagen 비디오로 평가
            eval_result = trainer.evaluate('experiment_videos/07_volkswagen.mp4', frame_idx=55)
            
            print(f"\n   평가 (Frame 55):")
            print(f"   Baseline  - Corr: {eval_result['corr_base']:.4f}, Δ: {eval_result['delta_base']:.4f}")
            print(f"   U-Net     - Corr: {eval_result['corr_unet']:.4f}, Δ: {eval_result['delta_unet']:.4f}")
            
            improvement = (eval_result['corr_unet'] - eval_result['corr_base']) / eval_result['corr_base'] * 100
            print(f"   개선: {improvement:+.1f}%")
    
    # 모델 저장
    save_path = 'checkpoints/unet_spatial_focus.pth'
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"\n💾 모델 저장: {save_path}", flush=True)
    
    # 최종 평가
    print(f"\n{'='*60}", flush=True)
    print(f"🎯 최종 평가", flush=True)
    print(f"{'='*60}", flush=True)
    
    final_result = trainer.evaluate('experiment_videos/07_volkswagen.mp4', frame_idx=55)
    
    print(f"\nFrame 55:", flush=True)
    print(f"   Baseline  - Corr: {final_result['corr_base']:.4f}, Δ: {final_result['delta_base']:.4f}", flush=True)
    print(f"   U-Net     - Corr: {final_result['corr_unet']:.4f}, Δ: {final_result['delta_unet']:.4f}", flush=True)
    
    improvement = (final_result['corr_unet'] - final_result['corr_base']) / final_result['corr_base'] * 100
    print(f"\n   📈 Edge Correlation 개선: {improvement:+.1f}%", flush=True)
    
    print(f"\n✅ 완료!", flush=True)


if __name__ == '__main__':
    main()

