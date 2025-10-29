"""
샘플 비디오 다운로드 스크립트

공개 데이터셋에서 샘플 비디오를 다운로드합니다.
"""

import os
import urllib.request
from pathlib import Path


def download_sample_videos(output_dir: str = "sample_videos"):
    """
    샘플 비디오 다운로드
    
    여러 공개 소스에서 샘플 비디오를 다운로드합니다.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 샘플 비디오 URL 목록
    sample_videos = [
        {
            "name": "walking.mp4",
            "url": "http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerBlazes.mp4",
            "description": "일반 동작 비디오"
        },
        {
            "name": "sports.mp4", 
            "url": "http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerEscapes.mp4",
            "description": "스포츠 동작 비디오"
        }
    ]
    
    print("="*70)
    print("샘플 비디오 다운로드 시작")
    print("="*70)
    
    downloaded = []
    
    for video_info in sample_videos:
        name = video_info["name"]
        url = video_info["url"]
        description = video_info["description"]
        output_path = os.path.join(output_dir, name)
        
        # 이미 다운로드된 경우 스킵
        if os.path.exists(output_path):
            print(f"\n✅ {name} - 이미 존재함")
            print(f"   경로: {output_path}")
            downloaded.append(output_path)
            continue
        
        print(f"\n⬇️  {name} 다운로드 중...")
        print(f"   설명: {description}")
        print(f"   URL: {url}")
        
        try:
            # 다운로드 진행률 표시
            def report_progress(block_num, block_size, total_size):
                downloaded_mb = block_num * block_size / (1024 * 1024)
                total_mb = total_size / (1024 * 1024)
                if total_size > 0:
                    percent = min(100, (block_num * block_size * 100) / total_size)
                    print(f"\r   진행률: {percent:.1f}% ({downloaded_mb:.1f}/{total_mb:.1f} MB)", end="")
            
            urllib.request.urlretrieve(url, output_path, reporthook=report_progress)
            print(f"\n   ✅ 다운로드 완료: {output_path}")
            downloaded.append(output_path)
            
        except Exception as e:
            print(f"\n   ❌ 다운로드 실패: {e}")
    
    print("\n" + "="*70)
    print(f"다운로드 완료: {len(downloaded)}개 비디오")
    print("="*70)
    
    for path in downloaded:
        print(f"   - {path}")
    
    return downloaded


def download_pexels_video(output_dir: str = "sample_videos"):
    """
    Pexels에서 무료 비디오 다운로드 (수동 방법 안내)
    
    Pexels API 키가 필요하므로, 수동으로 다운로드하는 방법을 안내합니다.
    """
    print("\n" + "="*70)
    print("🎬 고품질 무료 비디오 다운로드 방법")
    print("="*70)
    print("""
다음 웹사이트에서 무료 비디오를 다운로드할 수 있습니다:

1. Pexels Videos (https://www.pexels.com/videos/)
   - 완전 무료, 저작권 걱정 없음
   - 고품질 HD 비디오
   - 추천 검색어: "walking", "running", "dancing", "sports"

2. Pixabay Videos (https://pixabay.com/videos/)
   - 무료 비디오 라이브러리
   - 다양한 카테고리

3. Videvo (https://www.videvo.net/)
   - 무료 스톡 비디오

다운로드 방법:
1. 위 사이트 중 하나 방문
2. 원하는 동작 검색 (예: "running", "jumping")
3. 비디오 다운로드 (MP4 형식)
4. 다운로드한 파일을 '{output_dir}' 폴더에 저장

또는 명령줄에서:
    # 예: youtube-dl로 샘플 비디오 다운로드
    # pip install yt-dlp
    # yt-dlp -f mp4 [VIDEO_URL] -o {output_dir}/video.mp4
""")
    print("="*70)


def list_videos(directory: str = "sample_videos"):
    """
    디렉토리 내 비디오 파일 목록 출력
    """
    if not os.path.exists(directory):
        print(f"❌ 디렉토리가 존재하지 않습니다: {directory}")
        return []
    
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    video_files = []
    
    for file in os.listdir(directory):
        if any(file.lower().endswith(ext) for ext in video_extensions):
            video_files.append(os.path.join(directory, file))
    
    if video_files:
        print(f"\n📁 발견된 비디오 파일 ({len(video_files)}개):")
        for i, path in enumerate(video_files, 1):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"   {i}. {os.path.basename(path)} ({size_mb:.1f} MB)")
    else:
        print(f"\n❌ {directory}에 비디오 파일이 없습니다.")
    
    return video_files


if __name__ == "__main__":
    print("\n" + "🎬 "*25)
    print("샘플 비디오 다운로드")
    print("🎬 "*25 + "\n")
    
    # 샘플 비디오 다운로드
    downloaded = download_sample_videos()
    
    # 고품질 비디오 다운로드 방법 안내
    download_pexels_video()
    
    # 현재 비디오 파일 목록
    all_videos = list_videos("sample_videos")
    
    if all_videos:
        print("\n✅ 다음 단계:")
        print("   python3 demo_real_video.py")
    else:
        print("\n⚠️  비디오를 다운로드하거나 sample_videos 폴더에 추가하세요.")

