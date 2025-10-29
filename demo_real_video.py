"""
실제 비디오에 ST-Focus 적용 데모

단일 비디오 파일을 로드하고 ST-Focus를 적용하여 결과를 출력합니다.
"""

import os
import sys
import torch
import argparse
from pathlib import Path

# 로컬 모듈 import
from st_focus import STFocus, compute_patch_importance
from video_utils import load_video_opencv, save_frames


def process_single_video(
    video_path: str,
    num_frames: int = 16,
    alpha: float = 5.0,
    beta: float = 10.0,
    tau: float = 0.1,
    downsample_factor: int = 4,
    output_dir: str = "output",
    save_visualizations: bool = True
):
    """
    단일 비디오 처리
    
    Args:
        video_path: 비디오 파일 경로
        num_frames: 추출할 프레임 수
        alpha: 공간 집중도 파라미터
        beta: 시간 집중도 파라미터
        tau: 시간 변화 기준값
        downsample_factor: 다운샘플링 비율
        output_dir: 출력 디렉토리
        save_visualizations: 시각화 저장 여부
    """
    print("\n" + "="*80)
    print("🎬 실제 비디오에 ST-Focus 적용")
    print("="*80)
    
    # 1. 비디오 로드
    print(f"\n📂 비디오 로드: {video_path}")
    if not os.path.exists(video_path):
        print(f"❌ 비디오 파일을 찾을 수 없습니다: {video_path}")
        return
    
    try:
        video = load_video_opencv(
            video_path,
            num_frames=num_frames,
            sample_strategy="uniform",
            target_size=(224, 224)
        )
    except Exception as e:
        print(f"❌ 비디오 로드 실패: {e}")
        print("\n💡 해결 방법:")
        print("   pip install opencv-python")
        return
    
    print(f"✅ 비디오 로드 완료: {video.shape}")
    
    # 2. ST-Focus 초기화
    print(f"\n🔧 ST-Focus 초기화")
    print(f"   - alpha (공간 집중도): {alpha}")
    print(f"   - beta (시간 집중도): {beta}")
    print(f"   - tau (시간 변화 기준): {tau}")
    print(f"   - downsample_factor: {downsample_factor}")
    
    st_focus = STFocus(
        alpha=alpha,
        beta=beta,
        tau=tau,
        downsample_factor=downsample_factor
    )
    
    # GPU 사용 가능하면 GPU로
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   - 장치: {device}")
    
    st_focus = st_focus.to(device)
    video = video.to(device)
    
    # 3. ST-Focus 적용
    print(f"\n⚙️  ST-Focus 계산 중...")
    
    with torch.no_grad():
        spatial_focus, temporal_focus, importance = st_focus(video)
    
    print(f"✅ 계산 완료!")
    
    # 4. 결과 출력
    print("\n" + "="*80)
    print("📊 결과 분석")
    print("="*80)
    
    print(f"\n🔲 Spatial Focus (공간 집중도)")
    print(f"   - Shape: {spatial_focus.shape}")
    print(f"   - 범위: [{spatial_focus.min():.4f}, {spatial_focus.max():.4f}]")
    print(f"   - 평균: {spatial_focus.mean():.4f}")
    print(f"   - 표준편차: {spatial_focus.std():.4f}")
    
    print(f"\n⏱️  Temporal Focus (시간 집중도)")
    print(f"   - Shape: {temporal_focus.shape}")
    print(f"   - 범위: [{temporal_focus.min():.4f}, {temporal_focus.max():.4f}]")
    print(f"   - 평균: {temporal_focus.mean():.4f}")
    print(f"   - 표준편차: {temporal_focus.std():.4f}")
    
    print(f"\n   프레임별 시간 집중도:")
    for t in range(len(temporal_focus)):
        val = temporal_focus[t].item()
        bar_length = int(val * 40)
        bar = "█" * bar_length + "░" * (40 - bar_length)
        print(f"   Frame {t:2d}: {bar} {val:.4f}")
    
    # 가장 중요한 프레임 찾기
    most_important_frame = temporal_focus.argmax().item()
    print(f"\n   🌟 가장 중요한 프레임: Frame {most_important_frame} (q={temporal_focus[most_important_frame]:.4f})")
    
    print(f"\n💫 Combined Importance (통합 중요도)")
    print(f"   - Shape: {importance.shape}")
    print(f"   - 범위: [{importance.min():.4f}, {importance.max():.4f}]")
    print(f"   - 평균: {importance.mean():.4f}")
    print(f"   - 표준편차: {importance.std():.4f}")
    
    # 5. 패치 단위 중요도
    print(f"\n🔲 Patch-Level Importance (패치 단위 중요도)")
    patch_importance = compute_patch_importance(importance, patch_size=16)
    print(f"   - Shape: {patch_importance.shape}")
    print(f"   - 패치 수: {patch_importance.shape[-1]} (14×14)")
    print(f"   - 범위: [{patch_importance.min():.4f}, {patch_importance.max():.4f}]")
    
    # Top-K 패치 분석
    for k_percent in [25, 50, 75]:
        k = int(patch_importance.shape[-1] * k_percent / 100)
        print(f"\n   📌 Top-{k_percent}% 패치 선택 시:")
        print(f"      - 선택 패치 수: {k}개")
        print(f"      - 연산량 감소: ~{100-k_percent}%")
    
    # 6. 결과 저장
    if save_visualizations:
        print(f"\n💾 결과 저장 중...")
        os.makedirs(output_dir, exist_ok=True)
        
        # 원본 프레임 저장
        video_cpu = video.cpu()
        save_frames(video_cpu, os.path.join(output_dir, "original"), prefix="frame")
        
        # 공간 집중도가 높은 프레임 저장 (heatmap overlay)
        try:
            import matplotlib
            matplotlib.use('Agg')  # GUI 없이 사용
            import matplotlib.pyplot as plt
            
            # 가장 중요한 프레임 시각화
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            
            frame_to_viz = most_important_frame
            
            # 원본 프레임
            frame_np = video_cpu[frame_to_viz].permute(1, 2, 0).numpy()
            axes[0, 0].imshow(frame_np)
            axes[0, 0].set_title(f'Original Frame {frame_to_viz}')
            axes[0, 0].axis('off')
            
            # 공간 집중도
            spatial_np = spatial_focus[frame_to_viz, 0].cpu().numpy()
            im1 = axes[0, 1].imshow(spatial_np, cmap='hot', vmin=0, vmax=1)
            axes[0, 1].set_title('Spatial Focus')
            axes[0, 1].axis('off')
            plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)
            
            # 통합 중요도
            importance_np = importance[frame_to_viz, 0].cpu().numpy()
            im2 = axes[0, 2].imshow(importance_np, cmap='hot', vmin=0, vmax=1)
            axes[0, 2].set_title('Combined Importance')
            axes[0, 2].axis('off')
            plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)
            
            # Overlay
            axes[1, 0].imshow(frame_np)
            axes[1, 0].imshow(spatial_np, cmap='hot', alpha=0.5)
            axes[1, 0].set_title('Spatial Focus Overlay')
            axes[1, 0].axis('off')
            
            axes[1, 1].imshow(frame_np)
            axes[1, 1].imshow(importance_np, cmap='hot', alpha=0.5)
            axes[1, 1].set_title('Importance Overlay')
            axes[1, 1].axis('off')
            
            # 시간 집중도 그래프
            temporal_np = temporal_focus.cpu().numpy()
            axes[1, 2].plot(range(len(temporal_np)), temporal_np, marker='o', linewidth=2)
            axes[1, 2].axvline(x=frame_to_viz, color='r', linestyle='--', linewidth=2)
            axes[1, 2].set_xlabel('Frame Index')
            axes[1, 2].set_ylabel('Temporal Focus')
            axes[1, 2].set_title('Temporal Focus over Time')
            axes[1, 2].grid(True, alpha=0.3)
            axes[1, 2].set_ylim([-0.05, 1.05])
            
            plt.suptitle(f'ST-Focus Results - {os.path.basename(video_path)}', 
                        fontsize=16, fontweight='bold')
            
            output_path = os.path.join(output_dir, "st_focus_result.png")
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"   ✅ 시각화 저장: {output_path}")
            
        except ImportError:
            print("   ⚠️  matplotlib이 없어서 시각화를 건너뜁니다")
            print("      설치: pip install matplotlib")
        
        # 통계 정보를 텍스트 파일로 저장
        stats_path = os.path.join(output_dir, "statistics.txt")
        with open(stats_path, 'w') as f:
            f.write("ST-Focus Results\n")
            f.write("="*80 + "\n\n")
            f.write(f"Video: {video_path}\n")
            f.write(f"Frames: {num_frames}\n")
            f.write(f"Resolution: 224x224\n\n")
            
            f.write("Parameters:\n")
            f.write(f"  alpha: {alpha}\n")
            f.write(f"  beta: {beta}\n")
            f.write(f"  tau: {tau}\n")
            f.write(f"  downsample_factor: {downsample_factor}\n\n")
            
            f.write("Spatial Focus:\n")
            f.write(f"  Mean: {spatial_focus.mean():.4f}\n")
            f.write(f"  Std: {spatial_focus.std():.4f}\n")
            f.write(f"  Min: {spatial_focus.min():.4f}\n")
            f.write(f"  Max: {spatial_focus.max():.4f}\n\n")
            
            f.write("Temporal Focus:\n")
            f.write(f"  Mean: {temporal_focus.mean():.4f}\n")
            f.write(f"  Std: {temporal_focus.std():.4f}\n")
            f.write(f"  Min: {temporal_focus.min():.4f}\n")
            f.write(f"  Max: {temporal_focus.max():.4f}\n\n")
            
            f.write("Per-frame Temporal Focus:\n")
            for t in range(len(temporal_focus)):
                f.write(f"  Frame {t:2d}: {temporal_focus[t]:.4f}\n")
            
            f.write(f"\nMost Important Frame: {most_important_frame}\n")
        
        print(f"   ✅ 통계 저장: {stats_path}")
    
    print("\n" + "="*80)
    print("✅ 처리 완료!")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description="실제 비디오에 ST-Focus 적용")
    parser.add_argument("--video", type=str, default=None, 
                       help="비디오 파일 경로")
    parser.add_argument("--frames", type=int, default=16,
                       help="추출할 프레임 수 (기본: 16)")
    parser.add_argument("--alpha", type=float, default=5.0,
                       help="공간 집중도 파라미터 (기본: 5.0)")
    parser.add_argument("--beta", type=float, default=10.0,
                       help="시간 집중도 파라미터 (기본: 10.0)")
    parser.add_argument("--tau", type=float, default=0.1,
                       help="시간 변화 기준값 (기본: 0.1)")
    parser.add_argument("--downsample", type=int, default=4,
                       help="다운샘플링 비율 (기본: 4)")
    parser.add_argument("--output", type=str, default="output",
                       help="출력 디렉토리 (기본: output)")
    
    args = parser.parse_args()
    
    # 비디오 파일 찾기
    if args.video is None:
        # sample_videos 디렉토리에서 자동으로 찾기
        sample_dir = "sample_videos"
        if os.path.exists(sample_dir):
            video_files = [f for f in os.listdir(sample_dir) 
                          if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))]
            if video_files:
                args.video = os.path.join(sample_dir, video_files[0])
                print(f"📹 자동 선택된 비디오: {args.video}")
            else:
                print("❌ sample_videos 디렉토리에 비디오 파일이 없습니다.")
                print("\n💡 다음 중 하나를 실행하세요:")
                print("   1. python3 download_sample_video.py  # 샘플 비디오 다운로드")
                print("   2. python3 demo_real_video.py --video YOUR_VIDEO.mp4")
                return
        else:
            print("❌ 비디오 파일을 지정해주세요.")
            print("\n사용법:")
            print("   python3 demo_real_video.py --video YOUR_VIDEO.mp4")
            print("\n또는 먼저 샘플 비디오를 다운로드하세요:")
            print("   python3 download_sample_video.py")
            return
    
    # 비디오 처리
    process_single_video(
        video_path=args.video,
        num_frames=args.frames,
        alpha=args.alpha,
        beta=args.beta,
        tau=args.tau,
        downsample_factor=args.downsample,
        output_dir=args.output,
        save_visualizations=True
    )


if __name__ == "__main__":
    main()

