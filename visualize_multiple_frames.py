"""
여러 프레임에 대한 Spatial Focus 비교 시각화
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from video_utils import load_video_opencv
from train_full_learnable import FullLearnableSpatialFocus, detect_edges


def visualize_multiple_frames(video_path, model_path=None, frame_indices=None, device='cpu'):
    """
    여러 프레임에 대한 비교 시각화
    
    Args:
        video_path: 비디오 경로
        model_path: 학습된 모델 경로 (None이면 현재 메모리의 모델 사용)
        frame_indices: 시각화할 프레임 인덱스 리스트 (None이면 균등 샘플링)
        device: 'cpu' or 'cuda'
    """
    
    # 프레임 인덱스 결정
    if frame_indices is None:
        # 균등하게 4개 프레임 선택
        frame_indices = [0, 5, 10, 15]
        num_frames_to_load = 16
    else:
        # 요청된 프레임 중 최대 인덱스 + 여유분
        num_frames_to_load = max(frame_indices) + 5
    
    # 비디오 로드
    print(f"\n📹 비디오 로드: {video_path}")
    video = load_video_opencv(video_path, num_frames=num_frames_to_load, target_size=(224, 224))
    video = video.to(device)
    
    print(f"   선택된 프레임: {frame_indices}")
    
    # 모델 로드
    if model_path:
        print(f"\n🔧 모델 로드: {model_path}")
        model = FullLearnableSpatialFocus(alpha=5.0, base_channels=32).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    else:
        print("\n⚠️  모델 경로 없음 - Baseline만 시각화")
        model = None
    
    # 각 프레임에 대해 처리
    results = []
    
    print(f"\n🔄 프레임 처리 중...")
    for frame_idx in frame_indices:
        frame = video[frame_idx:frame_idx+1]
        
        # Edge GT
        with torch.no_grad():
            edge_gt = detect_edges(frame)
        
        # Baseline
        with torch.no_grad():
            H, W = frame.shape[-2:]
            frame_down = F.interpolate(frame, size=(56, 56), mode='bilinear', align_corners=False)
            frame_recon_baseline = F.interpolate(frame_down, size=(H, W), mode='bilinear', align_corners=False)
            delta_baseline = torch.abs(frame - frame_recon_baseline).mean(dim=1, keepdim=True)
            p_baseline = torch.sigmoid(5.0 * delta_baseline)
        
        # Learnable (if model exists)
        if model is not None:
            with torch.no_grad():
                p_learnable, frame_recon_learnable = model(frame)
                delta_learnable = torch.abs(frame - frame_recon_learnable).mean(dim=1, keepdim=True)
        else:
            p_learnable = None
            delta_learnable = None
        
        # CPU로 이동
        result = {
            'frame_idx': frame_idx,
            'frame': frame[0].cpu().permute(1, 2, 0).numpy(),
            'edge_gt': edge_gt[0, 0].cpu().numpy(),
            'delta_baseline': delta_baseline[0, 0].cpu().numpy(),
            'p_baseline': p_baseline[0, 0].cpu().numpy(),
        }
        
        if p_learnable is not None:
            result['delta_learnable'] = delta_learnable[0, 0].cpu().numpy()
            result['p_learnable'] = p_learnable[0, 0].cpu().numpy()
        
        results.append(result)
        print(f"   ✅ Frame {frame_idx} 처리 완료")
    
    # 시각화
    print(f"\n🎨 시각화 생성 중...")
    
    # Figure 크기 계산
    num_frames = len(frame_indices)
    has_learnable = model is not None
    
    if has_learnable:
        # Baseline + Learnable
        fig, axes = plt.subplots(num_frames, 6, figsize=(24, 4*num_frames))
    else:
        # Baseline만
        fig, axes = plt.subplots(num_frames, 4, figsize=(16, 4*num_frames))
    
    if num_frames == 1:
        axes = axes.reshape(1, -1)
    
    for i, result in enumerate(results):
        frame_idx = result['frame_idx']
        
        # Column 0: Original
        axes[i, 0].imshow(result['frame'])
        axes[i, 0].set_title(f'Frame {frame_idx}: Original', fontsize=12, fontweight='bold')
        axes[i, 0].axis('off')
        
        # Column 1: Edge GT
        im1 = axes[i, 1].imshow(result['edge_gt'], cmap='hot', vmin=0, vmax=1)
        axes[i, 1].set_title(f'Frame {frame_idx}: Edge GT', fontsize=12, color='blue')
        axes[i, 1].axis('off')
        plt.colorbar(im1, ax=axes[i, 1], fraction=0.046)
        
        # Column 2: Baseline Delta
        im2 = axes[i, 2].imshow(result['delta_baseline'], cmap='hot')
        axes[i, 2].set_title(f'Frame {frame_idx}: Baseline Δ\n(Mean: {result["delta_baseline"].mean():.4f})', 
                            fontsize=11)
        axes[i, 2].axis('off')
        plt.colorbar(im2, ax=axes[i, 2], fraction=0.046)
        
        # Column 3: Baseline Focus
        im3 = axes[i, 3].imshow(result['p_baseline'], cmap='hot', vmin=0, vmax=1)
        corr_baseline = np.corrcoef(result['edge_gt'].flatten(), 
                                    result['p_baseline'].flatten())[0,1]
        axes[i, 3].set_title(f'Frame {frame_idx}: Baseline Focus\n(Corr: {corr_baseline:.4f})', 
                            fontsize=11)
        axes[i, 3].axis('off')
        plt.colorbar(im3, ax=axes[i, 3], fraction=0.046)
        
        if has_learnable:
            # Column 4: Learnable Delta
            im4 = axes[i, 4].imshow(result['delta_learnable'], cmap='hot')
            axes[i, 4].set_title(f'Frame {frame_idx}: Learnable Δ\n(Mean: {result["delta_learnable"].mean():.4f})', 
                                fontsize=11, color='green')
            axes[i, 4].axis('off')
            plt.colorbar(im4, ax=axes[i, 4], fraction=0.046)
            
            # Column 5: Learnable Focus
            im5 = axes[i, 5].imshow(result['p_learnable'], cmap='hot', vmin=0, vmax=1)
            corr_learnable = np.corrcoef(result['edge_gt'].flatten(), 
                                        result['p_learnable'].flatten())[0,1]
            axes[i, 5].set_title(f'Frame {frame_idx}: Learnable Focus\n(Corr: {corr_learnable:.4f})', 
                                fontsize=11, color='green')
            axes[i, 5].axis('off')
            plt.colorbar(im5, ax=axes[i, 5], fraction=0.046)
    
    if has_learnable:
        plt.suptitle('Multiple Frames: Baseline vs Full Learnable', 
                    fontsize=16, fontweight='bold', y=0.995)
    else:
        plt.suptitle('Multiple Frames: Baseline Only', 
                    fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    
    output_path = 'output_multiple_frames_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n💾 시각화 저장: {output_path}")
    plt.close()
    
    # 통계 출력
    print(f"\n📊 프레임별 통계:")
    print(f"{'Frame':<8} {'Baseline Corr':<15} {'Baseline Δ':<15} {'Learnable Corr':<15} {'Learnable Δ':<15}")
    print("-" * 75)
    
    for result in results:
        frame_idx = result['frame_idx']
        corr_baseline = np.corrcoef(result['edge_gt'].flatten(), 
                                    result['p_baseline'].flatten())[0,1]
        delta_baseline_mean = result['delta_baseline'].mean()
        
        if has_learnable:
            corr_learnable = np.corrcoef(result['edge_gt'].flatten(), 
                                        result['p_learnable'].flatten())[0,1]
            delta_learnable_mean = result['delta_learnable'].mean()
            print(f"{frame_idx:<8} {corr_baseline:<15.4f} {delta_baseline_mean:<15.4f} "
                  f"{corr_learnable:<15.4f} {delta_learnable_mean:<15.4f}")
        else:
            print(f"{frame_idx:<8} {corr_baseline:<15.4f} {delta_baseline_mean:<15.4f} "
                  f"{'N/A':<15} {'N/A':<15}")
    
    print(f"\n✅ 완료!")


def main():
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description="여러 프레임 비교 시각화")
    parser.add_argument("--video", type=str, default=None, help="비디오 경로")
    parser.add_argument("--model", type=str, default=None, help="학습된 모델 경로 (.pth)")
    parser.add_argument("--frames", type=int, nargs='+', default=None, 
                       help="프레임 인덱스 (예: --frames 0 5 10 15)")
    args = parser.parse_args()
    
    print("\n" + "🎬 "*30)
    print("Multiple Frames Comparison")
    print("🎬 "*30)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥️  Device: {device}")
    
    # 비디오 경로 결정
    if args.video is None:
        # 기본값: experiment_videos의 첫 번째 비디오
        import glob
        videos = glob.glob("experiment_videos/*.mp4")
        if videos:
            video_path = videos[0]
            print(f"   자동 선택: {video_path}")
        else:
            print("❌ 비디오를 찾을 수 없습니다!")
            return
    else:
        video_path = args.video
    
    # 시각화
    visualize_multiple_frames(
        video_path=video_path,
        model_path=args.model,
        frame_indices=args.frames,
        device=device
    )


if __name__ == "__main__":
    main()


