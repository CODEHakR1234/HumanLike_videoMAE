"""
Spatio-Temporal Focus Masking Module

This module implements a selective attention mechanism for video understanding
that mimics human visual attention by focusing on important spatio-temporal regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class SpatialFocus(nn.Module):
    """
    Spatial Focus Module
    
    Computes spatial importance by comparing original frames with 
    down-upsampled versions to identify detail-rich regions.
    
    Args:
        alpha (float): Sharpness parameter for sigmoid function
        downsample_factor (int): Factor by which to downsample frames
    """
    
    def __init__(self, alpha: float = 5.0, downsample_factor: int = 4):
        super().__init__()
        self.alpha = alpha
        self.downsample_factor = downsample_factor
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute spatial focus map for input frames.
        
        Args:
            x: Input tensor of shape (B, T, C, H, W) or (T, C, H, W)
                B: batch size, T: temporal frames, C: channels, H: height, W: width
        
        Returns:
            p: Spatial focus map of shape (B, T, 1, H, W) or (T, 1, H, W)
               Values in range [0, 1] indicating spatial importance
        """
        original_shape = x.shape
        has_batch = len(original_shape) == 5
        
        # Reshape to (B*T, C, H, W) for processing
        if has_batch:
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)
        else:
            T, C, H, W = x.shape
            B = 1
            x = x.view(T, C, H, W)
        
        # Down-sample and up-sample to get baseline reconstruction
        # w_t = Upsample(Downsample(x_t))
        H_down = H // self.downsample_factor
        W_down = W // self.downsample_factor
        
        # Downsample
        x_down = F.interpolate(
            x, 
            size=(H_down, W_down), 
            mode='bilinear', 
            align_corners=False
        )
        
        # Upsample back to original size
        w = F.interpolate(
            x_down, 
            size=(H, W), 
            mode='bilinear', 
            align_corners=False
        )
        
        # Compute difference: Δ_t = |x_t - w_t|
        delta = torch.abs(x - w)
        
        # Average across channels to get single importance map per frame
        delta = delta.mean(dim=1, keepdim=True)  # (B*T, 1, H, W)
        
        # Apply sigmoid to normalize to [0, 1]: p_t = σ(α · Δ_t)
        p = torch.sigmoid(self.alpha * delta)
        
        # Reshape back to original batch structure
        if has_batch:
            p = p.view(B, T, 1, H, W)
        else:
            p = p.view(T, 1, H, W)
        
        return p


class TemporalFocus(nn.Module):
    """
    Temporal Focus Module
    
    Computes temporal importance by measuring changes between consecutive frames
    to identify action/event occurrence moments.
    
    Args:
        beta (float): Slope parameter for sigmoid gate
        tau (float): Threshold for temporal change baseline
    """
    
    def __init__(self, beta: float = 10.0, tau: float = 0.1):
        super().__init__()
        self.beta = beta
        self.tau = tau
    
    def forward(self, x_focus: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal focus weights for input frames.
        
        Args:
            x_focus: Input tensor (spatially focused or original) of shape (B, T, C, H, W) or (T, C, H, W)
        
        Returns:
            q: Temporal focus weights of shape (B, T) or (T,)
               Values in range [0, 1] indicating temporal importance
        """
        original_shape = x_focus.shape
        has_batch = len(original_shape) == 5
        
        if has_batch:
            B, T, C, H, W = x_focus.shape
        else:
            T, C, H, W = x_focus.shape
            B = 1
            x_focus = x_focus.unsqueeze(0)  # Add batch dimension
        
        # Compute frame-to-frame difference: e_t = mean(|x_t^focus - x_{t-1}^focus|)
        # For t=0, use zero difference
        e = torch.zeros(B, T, device=x_focus.device, dtype=x_focus.dtype)
        
        for t in range(1, T):
            # Compute absolute difference between consecutive frames
            frame_diff = torch.abs(x_focus[:, t] - x_focus[:, t-1])
            # Average across all spatial dimensions (C, H, W)
            e[:, t] = frame_diff.mean(dim=(1, 2, 3))
        
        # For the first frame, we can either:
        # 1. Set e_0 = 0 (no previous frame to compare)
        # 2. Set e_0 = mean(e) (average importance)
        # Here we use option 1 (already set to zero)
        
        # Apply sigmoid with threshold: q_t = σ(β · (e_t - τ))
        q = torch.sigmoid(self.beta * (e - self.tau))
        
        # Remove batch dimension if input didn't have it
        if not has_batch:
            q = q.squeeze(0)  # (T,)
        
        return q


class STFocus(nn.Module):
    """
    Spatio-Temporal Focus Module
    
    Combines spatial and temporal focus to compute overall importance
    for each spatio-temporal patch in a video.
    
    Args:
        alpha (float): Spatial focus sharpness parameter
        beta (float): Temporal focus slope parameter
        tau (float): Temporal change threshold
        downsample_factor (int): Spatial downsampling factor
    """
    
    def __init__(
        self, 
        alpha: float = 5.0, 
        beta: float = 10.0, 
        tau: float = 0.1,
        downsample_factor: int = 4
    ):
        super().__init__()
        self.spatial_focus = SpatialFocus(alpha=alpha, downsample_factor=downsample_factor)
        self.temporal_focus = TemporalFocus(beta=beta, tau=tau)
    
    def forward(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute spatio-temporal focus for input video.
        
        Args:
            x: Input video tensor of shape (B, T, C, H, W) or (T, C, H, W)
        
        Returns:
            p: Spatial focus map of shape (B, T, 1, H, W) or (T, 1, H, W)
            q: Temporal focus weights of shape (B, T) or (T,)
            importance: Combined importance map (B, T, 1, H, W) or (T, 1, H, W)
                       Computed as p_t * q_t
        """
        # Compute spatial focus
        p = self.spatial_focus(x)
        
        # Compute temporal focus using spatially-focused features
        # Multiply input by spatial focus for temporal computation
        has_batch = len(x.shape) == 5
        if has_batch:
            B, T, C, H, W = x.shape
            x_weighted = x * p  # Broadcasting: (B,T,C,H,W) * (B,T,1,H,W)
        else:
            T, C, H, W = x.shape
            x_weighted = x * p  # Broadcasting: (T,C,H,W) * (T,1,H,W)
        
        q = self.temporal_focus(x_weighted)
        
        # Combine spatial and temporal focus: importance = p_t * q_t
        if has_batch:
            q_expanded = q.view(B, T, 1, 1, 1)  # (B, T, 1, 1, 1)
        else:
            q_expanded = q.view(T, 1, 1, 1)  # (T, 1, 1, 1)
        
        importance = p * q_expanded  # Element-wise multiplication with broadcasting
        
        return p, q, importance


def compute_patch_importance(
    importance_map: torch.Tensor,
    patch_size: int = 16
) -> torch.Tensor:
    """
    Convert pixel-level importance map to patch-level importance.
    
    Args:
        importance_map: Importance map of shape (B, T, 1, H, W) or (T, 1, H, W)
        patch_size: Size of each patch (default: 16x16)
    
    Returns:
        patch_importance: Patch-level importance of shape (B, T, num_patches) or (T, num_patches)
    """
    has_batch = len(importance_map.shape) == 5
    
    if has_batch:
        B, T, _, H, W = importance_map.shape
    else:
        T, _, H, W = importance_map.shape
        B = 1
        importance_map = importance_map.unsqueeze(0)
    
    # Compute number of patches
    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    num_patches = num_patches_h * num_patches_w
    
    # Reshape to patches and compute mean importance per patch
    # (B, T, 1, H, W) -> (B, T, 1, num_patches_h, patch_size, num_patches_w, patch_size)
    patches = importance_map.view(
        B, T, 1,
        num_patches_h, patch_size,
        num_patches_w, patch_size
    )
    
    # Average within each patch: (B, T, 1, num_patches_h, num_patches_w)
    patch_importance = patches.mean(dim=(2, 4, 6))
    
    # Flatten spatial dimensions: (B, T, num_patches)
    patch_importance = patch_importance.view(B, T, num_patches)
    
    if not has_batch:
        patch_importance = patch_importance.squeeze(0)
    
    return patch_importance


if __name__ == "__main__":
    # Example usage and testing
    print("Testing Spatio-Temporal Focus Module\n")
    
    # Create dummy video input: 2 batches, 8 frames, 3 channels, 224x224
    B, T, C, H, W = 2, 8, 3, 224, 224
    x = torch.randn(B, T, C, H, W)
    
    print(f"Input shape: {x.shape}")
    
    # Initialize ST-Focus module
    st_focus = STFocus(alpha=5.0, beta=10.0, tau=0.1, downsample_factor=4)
    
    # Compute focus
    p, q, importance = st_focus(x)
    
    print(f"\nSpatial Focus (p) shape: {p.shape}")
    print(f"Temporal Focus (q) shape: {q.shape}")
    print(f"Combined Importance shape: {importance.shape}")
    
    print(f"\nSpatial Focus stats:")
    print(f"  Min: {p.min().item():.4f}, Max: {p.max().item():.4f}, Mean: {p.mean().item():.4f}")
    
    print(f"\nTemporal Focus stats:")
    print(f"  Min: {q.min().item():.4f}, Max: {q.max().item():.4f}, Mean: {q.mean().item():.4f}")
    print(f"  Values per frame (batch 0): {q[0].cpu().numpy()}")
    
    print(f"\nCombined Importance stats:")
    print(f"  Min: {importance.min().item():.4f}, Max: {importance.max().item():.4f}, Mean: {importance.mean().item():.4f}")
    
    # Test patch-level importance
    patch_importance = compute_patch_importance(importance, patch_size=16)
    print(f"\nPatch-level Importance shape: {patch_importance.shape}")
    print(f"  Number of patches: {patch_importance.shape[-1]}")
    print(f"  Min: {patch_importance.min().item():.4f}, Max: {patch_importance.max().item():.4f}")
    
    # Test with single video (no batch dimension)
    print("\n" + "="*60)
    print("Testing with single video (no batch dimension)\n")
    x_single = torch.randn(T, C, H, W)
    print(f"Input shape: {x_single.shape}")
    
    p_s, q_s, importance_s = st_focus(x_single)
    print(f"\nSpatial Focus (p) shape: {p_s.shape}")
    print(f"Temporal Focus (q) shape: {q_s.shape}")
    print(f"Combined Importance shape: {importance_s.shape}")
    
    patch_importance_s = compute_patch_importance(importance_s, patch_size=16)
    print(f"\nPatch-level Importance shape: {patch_importance_s.shape}")


