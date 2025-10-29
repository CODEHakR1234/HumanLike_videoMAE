"""
Video loading and preprocessing utilities

실제 비디오 파일을 로드하고 전처리하는 유틸리티 함수들
"""

import torch
import numpy as np
from typing import Tuple, Optional
import warnings


def load_video_opencv(
    video_path: str,
    num_frames: int = 16,
    sample_strategy: str = "uniform",
    target_size: Tuple[int, int] = (224, 224)
) -> torch.Tensor:
    """
    OpenCV를 사용하여 비디오 로드
    
    Args:
        video_path: 비디오 파일 경로
        num_frames: 추출할 프레임 수
        sample_strategy: "uniform" (균등 샘플링) 또는 "consecutive" (연속 프레임)
        target_size: (H, W) 크기로 리사이즈
    
    Returns:
        video: (T, C, H, W) 텐서
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("OpenCV가 필요합니다: pip install opencv-python")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"비디오를 열 수 없습니다: {video_path}")
    
    # 비디오 정보 가져오기
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"📹 비디오 정보:")
    print(f"   - 총 프레임: {total_frames}")
    print(f"   - FPS: {fps:.2f}")
    print(f"   - 해상도: {width}x{height}")
    print(f"   - 길이: {total_frames/fps:.2f}초")
    
    # 프레임 인덱스 결정
    if sample_strategy == "uniform":
        # 균등하게 샘플링
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    elif sample_strategy == "consecutive":
        # 중간부터 연속 프레임
        start_idx = max(0, (total_frames - num_frames) // 2)
        frame_indices = np.arange(start_idx, min(start_idx + num_frames, total_frames))
    else:
        raise ValueError(f"Unknown sample_strategy: {sample_strategy}")
    
    print(f"   - 선택된 프레임: {len(frame_indices)}개")
    
    # 프레임 읽기
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if not ret:
            warnings.warn(f"프레임 {idx}를 읽을 수 없습니다")
            continue
        
        # BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize
        if target_size is not None:
            frame = cv2.resize(frame, target_size)
        
        frames.append(frame)
    
    cap.release()
    
    if len(frames) == 0:
        raise ValueError("프레임을 읽을 수 없습니다")
    
    # List to numpy array: (T, H, W, C)
    frames = np.stack(frames, axis=0)
    
    # Normalize to [0, 1]
    frames = frames.astype(np.float32) / 255.0
    
    # Convert to torch tensor: (T, C, H, W)
    video = torch.from_numpy(frames).permute(0, 3, 1, 2)
    
    print(f"   - 출력 shape: {video.shape}")
    
    return video


def load_video_torchvision(
    video_path: str,
    num_frames: int = 16,
    target_size: Tuple[int, int] = (224, 224)
) -> torch.Tensor:
    """
    TorchVision을 사용하여 비디오 로드
    
    Args:
        video_path: 비디오 파일 경로
        num_frames: 추출할 프레임 수
        target_size: (H, W) 크기로 리사이즈
    
    Returns:
        video: (T, C, H, W) 텐서
    """
    try:
        from torchvision.io import read_video
        import torchvision.transforms as transforms
    except ImportError:
        raise ImportError("TorchVision이 필요합니다: pip install torchvision")
    
    # 비디오 읽기
    video, audio, info = read_video(video_path, pts_unit='sec')
    # video shape: (T, H, W, C)
    
    total_frames = video.shape[0]
    fps = info['video_fps']
    
    print(f"📹 비디오 정보:")
    print(f"   - 총 프레임: {total_frames}")
    print(f"   - FPS: {fps:.2f}")
    print(f"   - 원본 shape: {video.shape}")
    
    # 균등 샘플링
    frame_indices = torch.linspace(0, total_frames - 1, num_frames).long()
    video = video[frame_indices]
    
    # (T, H, W, C) -> (T, C, H, W)
    video = video.permute(0, 3, 1, 2)
    
    # Normalize
    video = video.float() / 255.0
    
    # Resize
    if target_size is not None:
        resize = transforms.Resize(target_size)
        video = resize(video)
    
    print(f"   - 출력 shape: {video.shape}")
    
    return video


def normalize_video(
    video: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> torch.Tensor:
    """
    ImageNet 통계로 비디오 정규화
    
    Args:
        video: (T, C, H, W) 또는 (B, T, C, H, W)
        mean: RGB 평균
        std: RGB 표준편차
    
    Returns:
        normalized_video: 정규화된 비디오
    """
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    
    if video.dim() == 5:  # (B, T, C, H, W)
        mean = mean.view(1, 1, 3, 1, 1)
        std = std.view(1, 1, 3, 1, 1)
    elif video.dim() == 4:  # (T, C, H, W)
        mean = mean.view(1, 3, 1, 1)
        std = std.view(1, 3, 1, 1)
    
    return (video - mean) / std


def denormalize_video(
    video: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> torch.Tensor:
    """
    정규화된 비디오를 원래대로 복원
    """
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    
    if video.dim() == 5:  # (B, T, C, H, W)
        mean = mean.view(1, 1, 3, 1, 1)
        std = std.view(1, 1, 3, 1, 1)
    elif video.dim() == 4:  # (T, C, H, W)
        mean = mean.view(1, 3, 1, 1)
        std = std.view(1, 3, 1, 1)
    
    video = video * std + mean
    return torch.clamp(video, 0, 1)


def save_frames(
    video: torch.Tensor,
    output_dir: str,
    prefix: str = "frame"
):
    """
    비디오 프레임을 이미지로 저장
    
    Args:
        video: (T, C, H, W) 텐서
        output_dir: 출력 디렉토리
        prefix: 파일명 접두사
    """
    import os
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("PIL이 필요합니다: pip install Pillow")
    
    os.makedirs(output_dir, exist_ok=True)
    
    for t in range(video.shape[0]):
        frame = video[t].permute(1, 2, 0).cpu().numpy()  # (H, W, C)
        frame = (frame * 255).astype(np.uint8)
        
        img = Image.fromarray(frame)
        img.save(os.path.join(output_dir, f"{prefix}_{t:04d}.png"))
    
    print(f"✅ {video.shape[0]}개 프레임 저장: {output_dir}")


if __name__ == "__main__":
    print("이 파일은 비디오 로딩 유틸리티를 제공합니다.")
    print("demo_real_video.py에서 사용 예제를 확인하세요.")

