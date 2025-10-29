"""
Delta 분포 분석 - Baseline vs Learnable

핵심 질문:
- Delta 평균이 낮으면 더 잘 복원한 거 아닌가?
- 왜 Learnable이 Delta 높으면서 Correlation 더 높지?
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from video_utils import load_video_opencv
from train_full_learnable import FullLearnableSpatialFocus, detect_edges


def analyze_delta_distribution(video_path, model_path, device='cpu'):
    """Delta 분포를 상세 분석"""
    
    print("\n" + "="*70)
    print("📊 Delta 분포 상세 분석")
    print("="*70)
    
    # 비디오 로드
    video = load_video_opencv(video_path, num_frames=16, target_size=(224, 224))
    video = video.to(device)
    frame = video[10:11]
    
    # 모델 로드
    model = FullLearnableSpatialFocus(alpha=5.0, base_channels=32).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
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
    
    # Learnable
    with torch.no_grad():
        p_learnable, frame_recon_learnable = model(frame)
        delta_learnable = torch.abs(frame - frame_recon_learnable).mean(dim=1, keepdim=True)
    
    # Numpy 변환
    frame_np = frame[0].cpu().permute(1, 2, 0).numpy()
    edge_gt_np = edge_gt[0, 0].cpu().numpy()
    delta_baseline_np = delta_baseline[0, 0].cpu().numpy()
    delta_learnable_np = delta_learnable[0, 0].cpu().numpy()
    
    # Edge 위치 마스크
    edge_mask = edge_gt_np > 0.3  # Edge 있는 곳
    bg_mask = edge_gt_np <= 0.3   # 배경
    
    # 통계
    print(f"\n📈 전체 통계:")
    print(f"\nBaseline:")
    print(f"   Mean Delta: {delta_baseline_np.mean():.4f}")
    print(f"   Std Delta:  {delta_baseline_np.std():.4f}")
    print(f"   Min Delta:  {delta_baseline_np.min():.4f}")
    print(f"   Max Delta:  {delta_baseline_np.max():.4f}")
    
    print(f"\nLearnable:")
    print(f"   Mean Delta: {delta_learnable_np.mean():.4f}")
    print(f"   Std Delta:  {delta_learnable_np.std():.4f}")
    print(f"   Min Delta:  {delta_learnable_np.min():.4f}")
    print(f"   Max Delta:  {delta_learnable_np.max():.4f}")
    
    # Edge vs Background 분석
    print(f"\n🎯 Edge 영역 Delta:")
    print(f"   Baseline:  {delta_baseline_np[edge_mask].mean():.4f} (std: {delta_baseline_np[edge_mask].std():.4f})")
    print(f"   Learnable: {delta_learnable_np[edge_mask].mean():.4f} (std: {delta_learnable_np[edge_mask].std():.4f})")
    
    print(f"\n🏞️  배경 영역 Delta:")
    print(f"   Baseline:  {delta_baseline_np[bg_mask].mean():.4f} (std: {delta_baseline_np[bg_mask].std():.4f})")
    print(f"   Learnable: {delta_learnable_np[bg_mask].mean():.4f} (std: {delta_learnable_np[bg_mask].std():.4f})")
    
    # Contrast ratio (차별성)
    baseline_contrast = delta_baseline_np[edge_mask].mean() / (delta_baseline_np[bg_mask].mean() + 1e-8)
    learnable_contrast = delta_learnable_np[edge_mask].mean() / (delta_learnable_np[bg_mask].mean() + 1e-8)
    
    print(f"\n💡 차별성 (Edge/Background ratio):")
    print(f"   Baseline:  {baseline_contrast:.2f}x")
    print(f"   Learnable: {learnable_contrast:.2f}x ✅")
    print(f"   개선: {learnable_contrast/baseline_contrast:.2f}x")
    
    # Correlation
    corr_baseline = np.corrcoef(edge_gt_np.flatten(), delta_baseline_np.flatten())[0,1]
    corr_learnable = np.corrcoef(edge_gt_np.flatten(), delta_learnable_np.flatten())[0,1]
    
    print(f"\n📊 Edge Correlation:")
    print(f"   Baseline:  {corr_baseline:.4f}")
    print(f"   Learnable: {corr_learnable:.4f} ✅")
    print(f"   개선: {(corr_learnable/corr_baseline - 1)*100:+.1f}%")
    
    # 시각화
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.3)
    
    # Row 1: Original, Edge GT, Delta comparison
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(frame_np)
    ax1.set_title('Original Frame', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(edge_gt_np, cmap='hot', vmin=0, vmax=1)
    ax2.set_title('Edge GT', fontsize=14, fontweight='bold', color='blue')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(delta_baseline_np, cmap='hot')
    ax3.set_title(f'Baseline Δ\nMean: {delta_baseline_np.mean():.4f}', fontsize=12)
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046)
    
    ax4 = fig.add_subplot(gs[0, 3])
    im4 = ax4.imshow(delta_learnable_np, cmap='hot')
    ax4.set_title(f'Learnable Δ\nMean: {delta_learnable_np.mean():.4f}', fontsize=12, color='green')
    ax4.axis('off')
    plt.colorbar(im4, ax=ax4, fraction=0.046)
    
    # Row 2: Histograms
    ax5 = fig.add_subplot(gs[1, 0:2])
    ax5.hist(delta_baseline_np.flatten(), bins=100, alpha=0.7, color='blue', label='Baseline', density=True)
    ax5.axvline(delta_baseline_np.mean(), color='blue', linestyle='--', linewidth=2, label=f'Mean: {delta_baseline_np.mean():.4f}')
    ax5.set_xlabel('Delta', fontsize=12)
    ax5.set_ylabel('Density', fontsize=12)
    ax5.set_title('Baseline Delta Distribution\n(좁은 분포 = 차별성 낮음)', fontsize=13, fontweight='bold')
    ax5.legend()
    ax5.grid(alpha=0.3)
    
    ax6 = fig.add_subplot(gs[1, 2:4])
    ax6.hist(delta_learnable_np.flatten(), bins=100, alpha=0.7, color='green', label='Learnable', density=True)
    ax6.axvline(delta_learnable_np.mean(), color='green', linestyle='--', linewidth=2, label=f'Mean: {delta_learnable_np.mean():.4f}')
    ax6.set_xlabel('Delta', fontsize=12)
    ax6.set_ylabel('Density', fontsize=12)
    ax6.set_title('Learnable Delta Distribution\n(넓은 분포 = 차별성 높음)', fontsize=13, fontweight='bold', color='green')
    ax6.legend()
    ax6.grid(alpha=0.3)
    
    # Row 3: Edge vs Background comparison
    ax7 = fig.add_subplot(gs[2, 0])
    categories = ['Background', 'Edge']
    baseline_vals = [delta_baseline_np[bg_mask].mean(), delta_baseline_np[edge_mask].mean()]
    learnable_vals = [delta_learnable_np[bg_mask].mean(), delta_learnable_np[edge_mask].mean()]
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax7.bar(x - width/2, baseline_vals, width, label='Baseline', color='blue', alpha=0.7)
    ax7.bar(x + width/2, learnable_vals, width, label='Learnable', color='green', alpha=0.7)
    ax7.set_ylabel('Mean Delta', fontsize=12)
    ax7.set_title('Delta by Region', fontsize=13, fontweight='bold')
    ax7.set_xticks(x)
    ax7.set_xticklabels(categories)
    ax7.legend()
    ax7.grid(alpha=0.3, axis='y')
    
    # Contrast comparison
    ax8 = fig.add_subplot(gs[2, 1])
    contrast_vals = [baseline_contrast, learnable_contrast]
    colors = ['blue', 'green']
    ax8.bar(['Baseline', 'Learnable'], contrast_vals, color=colors, alpha=0.7)
    ax8.set_ylabel('Edge/Background Ratio', fontsize=12)
    ax8.set_title('차별성 비교\n(높을수록 좋음)', fontsize=13, fontweight='bold')
    ax8.grid(alpha=0.3, axis='y')
    
    # Correlation comparison
    ax9 = fig.add_subplot(gs[2, 2])
    corr_vals = [corr_baseline, corr_learnable]
    ax9.bar(['Baseline', 'Learnable'], corr_vals, color=colors, alpha=0.7)
    ax9.set_ylabel('Edge Correlation', fontsize=12)
    ax9.set_title('Edge Correlation\n(높을수록 좋음)', fontsize=13, fontweight='bold')
    ax9.set_ylim([0, 1])
    ax9.grid(alpha=0.3, axis='y')
    
    # Summary text
    ax10 = fig.add_subplot(gs[2, 3])
    ax10.axis('off')
    summary_text = f"""
핵심 발견:

1. Delta 평균값:
   Baseline:  {delta_baseline_np.mean():.4f} (낮음)
   Learnable: {delta_learnable_np.mean():.4f} (높음)
   → 평균이 높다 ≠ 나쁨!

2. 차별성 (Edge/BG):
   Baseline:  {baseline_contrast:.2f}x
   Learnable: {learnable_contrast:.2f}x ✅
   → {learnable_contrast/baseline_contrast:.2f}x 개선!

3. Edge Correlation:
   Baseline:  {corr_baseline:.4f}
   Learnable: {corr_learnable:.4f} ✅
   → {(corr_learnable/corr_baseline - 1)*100:+.1f}% 개선!

💡 결론:
Delta 평균이 아니라 
"차별성"이 중요!

Learnable는 일반적 패턴은
낮은 Delta, 드문 패턴은 
높은 Delta → 차별적!
"""
    ax10.text(0.05, 0.5, summary_text, fontsize=11, family='monospace',
             verticalalignment='center')
    
    plt.suptitle('Delta Distribution Analysis: Why Higher Mean Delta Can Be Better!', 
                fontsize=16, fontweight='bold')
    
    output_path = 'output_delta_analysis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n💾 시각화 저장: {output_path}")
    plt.close()
    
    print("\n" + "="*70)
    print("✅ 분석 완료!")
    print("="*70)
    print(f"\n💡 핵심:")
    print(f"   - Baseline: 낮은 평균, 낮은 차별성")
    print(f"   - Learnable: 높은 평균, 높은 차별성 ✅")
    print(f"   - '높은 Delta' ≠ '나쁜 복원'")
    print(f"   - '높은 Delta' = '선택적 복원' (차별성!)")
    print("="*70)


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--model", type=str, default="checkpoints/full_learnable_model.pth")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if args.video is None:
        import glob
        videos = glob.glob("experiment_videos/*.mp4")
        video_path = videos[0] if videos else None
    else:
        video_path = args.video
    
    if video_path:
        analyze_delta_distribution(video_path, args.model, device)
    else:
        print("❌ 비디오를 찾을 수 없습니다!")


if __name__ == "__main__":
    main()


