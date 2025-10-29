"""
Visualization utilities for Spatio-Temporal Focus

시각화를 위한 유틸리티 함수들
"""

import torch
import numpy as np
from typing import Optional


def visualize_focus_maps(
    video: torch.Tensor,
    spatial_focus: torch.Tensor,
    temporal_focus: torch.Tensor,
    importance: torch.Tensor,
    frame_idx: int = 0,
    batch_idx: int = 0,
    save_path: Optional[str] = None
):
    """
    시각화 함수 (matplotlib 사용)
    
    Args:
        video: 입력 비디오 (B, T, C, H, W) or (T, C, H, W)
        spatial_focus: 공간 집중도 맵
        temporal_focus: 시간 집중도 가중치
        importance: 결합된 중요도 맵
        frame_idx: 시각화할 프레임 인덱스
        batch_idx: 시각화할 배치 인덱스 (배치가 있는 경우)
        save_path: 저장 경로 (선택사항)
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
    except ImportError:
        print("matplotlib이 설치되어 있지 않습니다. 'pip install matplotlib'로 설치해주세요.")
        return
    
    has_batch = len(video.shape) == 5
    
    if has_batch:
        frame = video[batch_idx, frame_idx].permute(1, 2, 0).cpu().numpy()
        spatial = spatial_focus[batch_idx, frame_idx, 0].cpu().numpy()
        importance_map = importance[batch_idx, frame_idx, 0].cpu().numpy()
        temporal = temporal_focus[batch_idx].cpu().numpy()
    else:
        frame = video[frame_idx].permute(1, 2, 0).cpu().numpy()
        spatial = spatial_focus[frame_idx, 0].cpu().numpy()
        importance_map = importance[frame_idx, 0].cpu().numpy()
        temporal = temporal_focus.cpu().numpy()
    
    # Normalize frame to [0, 1]
    frame = (frame - frame.min()) / (frame.max() - frame.min() + 1e-8)
    
    # Create figure
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Original Frame
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(frame)
    ax1.set_title(f'Original Frame (t={frame_idx})', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # 2. Spatial Focus
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(spatial, cmap='hot', vmin=0, vmax=1)
    ax2.set_title('Spatial Focus (p_t)', fontsize=12, fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    
    # 3. Combined Importance
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(importance_map, cmap='hot', vmin=0, vmax=1)
    ax3.set_title('Combined Importance (p_t × q_t)', fontsize=12, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
    
    # 4. Overlay Spatial Focus
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(frame)
    ax4.imshow(spatial, cmap='hot', alpha=0.5, vmin=0, vmax=1)
    ax4.set_title('Frame + Spatial Focus Overlay', fontsize=12, fontweight='bold')
    ax4.axis('off')
    
    # 5. Overlay Importance
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(frame)
    ax5.imshow(importance_map, cmap='hot', alpha=0.5, vmin=0, vmax=1)
    ax5.set_title('Frame + Importance Overlay', fontsize=12, fontweight='bold')
    ax5.axis('off')
    
    # 6. Temporal Focus Plot
    ax6 = fig.add_subplot(gs[1, 2])
    T = len(temporal)
    ax6.plot(range(T), temporal, marker='o', linewidth=2, markersize=8)
    ax6.axvline(x=frame_idx, color='r', linestyle='--', linewidth=2, label=f'Current Frame (t={frame_idx})')
    ax6.set_xlabel('Frame Index (t)', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Temporal Focus (q_t)', fontsize=11, fontweight='bold')
    ax6.set_title('Temporal Focus over Time', fontsize=12, fontweight='bold')
    ax6.grid(True, alpha=0.3)
    ax6.legend()
    ax6.set_ylim([-0.05, 1.05])
    
    plt.suptitle('Spatio-Temporal Focus Visualization', fontsize=16, fontweight='bold', y=0.98)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_patch_importance(
    patch_importance: torch.Tensor,
    frame_idx: int = 0,
    batch_idx: int = 0,
    patch_size: int = 16,
    image_size: int = 224,
    top_k: Optional[int] = None,
    save_path: Optional[str] = None
):
    """
    패치 단위 중요도 시각화
    
    Args:
        patch_importance: 패치 중요도 (B, T, num_patches) or (T, num_patches)
        frame_idx: 시각화할 프레임
        batch_idx: 시각화할 배치
        patch_size: 패치 크기
        image_size: 이미지 크기
        top_k: 상위 K개 패치 강조 (선택사항)
        save_path: 저장 경로
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("matplotlib이 설치되어 있지 않습니다.")
        return
    
    has_batch = len(patch_importance.shape) == 3
    
    if has_batch:
        patches = patch_importance[batch_idx, frame_idx].cpu().numpy()
    else:
        patches = patch_importance[frame_idx].cpu().numpy()
    
    num_patches_per_side = image_size // patch_size
    patch_grid = patches.reshape(num_patches_per_side, num_patches_per_side)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Heatmap
    ax1 = axes[0]
    im = ax1.imshow(patch_grid, cmap='hot', vmin=0, vmax=patches.max())
    ax1.set_title(f'Patch Importance Heatmap (Frame {frame_idx})', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Patch Column', fontsize=10)
    ax1.set_ylabel('Patch Row', fontsize=10)
    
    # Add grid
    for i in range(num_patches_per_side + 1):
        ax1.axhline(i - 0.5, color='gray', linewidth=0.5, alpha=0.3)
        ax1.axvline(i - 0.5, color='gray', linewidth=0.5, alpha=0.3)
    
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    
    # 2. Top-K patches highlighted
    if top_k is not None:
        ax2 = axes[1]
        ax2.imshow(patch_grid, cmap='gray', vmin=0, vmax=patches.max(), alpha=0.3)
        
        # Find top-k patches
        flat_indices = np.argsort(patches)[-top_k:]
        top_k_positions = [(idx // num_patches_per_side, idx % num_patches_per_side) 
                          for idx in flat_indices]
        
        # Highlight top-k
        for rank, (row, col) in enumerate(reversed(top_k_positions)):
            rect = mpatches.Rectangle(
                (col - 0.5, row - 0.5), 1, 1,
                linewidth=2, edgecolor='red', facecolor='none'
            )
            ax2.add_patch(rect)
            ax2.text(col, row, str(rank + 1), ha='center', va='center',
                    color='yellow', fontweight='bold', fontsize=10)
        
        ax2.set_title(f'Top-{top_k} Important Patches', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Patch Column', fontsize=10)
        ax2.set_ylabel('Patch Row', fontsize=10)
        
        for i in range(num_patches_per_side + 1):
            ax2.axhline(i - 0.5, color='gray', linewidth=0.5, alpha=0.3)
            ax2.axvline(i - 0.5, color='gray', linewidth=0.5, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Patch visualization saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def print_statistics(
    spatial_focus: torch.Tensor,
    temporal_focus: torch.Tensor,
    importance: torch.Tensor,
    batch_idx: int = 0
):
    """
    통계 정보 출력
    """
    print("\n" + "="*60)
    print("📊 Focus Statistics")
    print("="*60)
    
    has_batch = len(spatial_focus.shape) == 5
    
    if has_batch:
        sf = spatial_focus[batch_idx]
        tf = temporal_focus[batch_idx]
        imp = importance[batch_idx]
    else:
        sf = spatial_focus
        tf = temporal_focus
        imp = importance
    
    print(f"\n🔲 Spatial Focus:")
    print(f"   Shape: {sf.shape}")
    print(f"   Range: [{sf.min():.4f}, {sf.max():.4f}]")
    print(f"   Mean: {sf.mean():.4f}")
    print(f"   Std: {sf.std():.4f}")
    
    print(f"\n⏱️  Temporal Focus:")
    print(f"   Shape: {tf.shape}")
    print(f"   Range: [{tf.min():.4f}, {tf.max():.4f}]")
    print(f"   Mean: {tf.mean():.4f}")
    print(f"   Std: {tf.std():.4f}")
    print(f"   Per-frame values:")
    for t, val in enumerate(tf):
        print(f"      Frame {t:2d}: {val:.4f}")
    
    print(f"\n💫 Combined Importance:")
    print(f"   Shape: {imp.shape}")
    print(f"   Range: [{imp.min():.4f}, {imp.max():.4f}]")
    print(f"   Mean: {imp.mean():.4f}")
    print(f"   Std: {imp.std():.4f}")
    
    print("="*60)


if __name__ == "__main__":
    print("이 파일은 시각화 유틸리티를 제공합니다.")
    print("example_usage.py에서 사용 예제를 확인하세요.")


