"""
논문 실험용 데이터셋 다운로드 스크립트

UCF-101, HMDB-51 등 공개 데이터셋 자동 다운로드
"""

import os
import urllib.request
import zipfile
import sys
from pathlib import Path

try:
    import rarfile
    RARFILE_AVAILABLE = True
except ImportError:
    RARFILE_AVAILABLE = False


class DatasetDownloader:
    """데이터셋 다운로더"""
    
    def __init__(self, data_root="datasets"):
        self.data_root = data_root
        os.makedirs(data_root, exist_ok=True)
    
    def download_file(self, url, output_path, description=""):
        """파일 다운로드 (진행률 표시)"""
        print(f"\n📥 다운로드 중: {description}")
        print(f"   URL: {url}")
        print(f"   저장: {output_path}")
        
        def report_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100, (downloaded * 100) / total_size)
                downloaded_mb = downloaded / (1024 * 1024)
                total_mb = total_size / (1024 * 1024)
                print(f"\r   진행: {percent:.1f}% ({downloaded_mb:.1f}/{total_mb:.1f} MB)", end="")
        
        try:
            urllib.request.urlretrieve(url, output_path, reporthook=report_progress)
            print(f"\n   ✅ 다운로드 완료!")
            return True
        except Exception as e:
            print(f"\n   ❌ 다운로드 실패: {e}")
            return False
    
    def extract_archive(self, archive_path, extract_to):
        """압축 해제"""
        print(f"\n📦 압축 해제 중: {archive_path}")
        
        try:
            if archive_path.endswith('.zip'):
                with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_to)
            elif archive_path.endswith('.rar'):
                if not RARFILE_AVAILABLE:
                    print(f"   ❌ rarfile 모듈이 필요합니다")
                    print(f"   💡 설치: pip install rarfile")
                    print(f"   💡 또는 수동으로 압축 해제: {archive_path}")
                    return False
                with rarfile.RarFile(archive_path, 'r') as rar_ref:
                    rar_ref.extractall(extract_to)
            else:
                print(f"   ⚠️  지원하지 않는 압축 형식: {archive_path}")
                return False
            
            print(f"   ✅ 압축 해제 완료: {extract_to}")
            return True
        except Exception as e:
            print(f"   ❌ 압축 해제 실패: {e}")
            if archive_path.endswith('.rar'):
                print(f"   💡 rarfile 설치 필요: pip install rarfile")
                print(f"   💡 또는 수동으로 압축 해제하세요")
            return False
    
    def download_ucf101(self):
        """UCF-101 다운로드"""
        print("\n" + "="*80)
        print("📹 UCF-101 데이터셋 다운로드")
        print("="*80)
        
        dataset_dir = os.path.join(self.data_root, "UCF-101")
        os.makedirs(dataset_dir, exist_ok=True)
        
        # 비디오 다운로드
        video_url = "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar"
        video_path = os.path.join(dataset_dir, "UCF101.rar")
        
        if not os.path.exists(video_path):
            success = self.download_file(video_url, video_path, "UCF-101 Videos (6.5 GB)")
            if not success:
                print("\n⚠️  자동 다운로드 실패. 수동으로 다운로드하세요:")
                print(f"   1. 브라우저에서 열기: {video_url}")
                print(f"   2. 다운로드한 파일을 여기에 저장: {video_path}")
                return False
        else:
            print(f"\n✅ 이미 다운로드됨: {video_path}")
        
        # 압축 해제
        extract_dir = os.path.join(dataset_dir, "videos")
        if not os.path.exists(extract_dir):
            self.extract_archive(video_path, dataset_dir)
        
        # Train/Test split 다운로드
        split_url = "https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip"
        split_path = os.path.join(dataset_dir, "splits.zip")
        
        if not os.path.exists(split_path):
            self.download_file(split_url, split_path, "Train/Test Splits")
            self.extract_archive(split_path, dataset_dir)
        
        print("\n" + "="*80)
        print("✅ UCF-101 다운로드 완료!")
        print("="*80)
        print(f"📁 위치: {dataset_dir}")
        return True
    
    def download_hmdb51(self):
        """HMDB-51 다운로드"""
        print("\n" + "="*80)
        print("📹 HMDB-51 데이터셋 다운로드")
        print("="*80)
        
        dataset_dir = os.path.join(self.data_root, "HMDB-51")
        os.makedirs(dataset_dir, exist_ok=True)
        
        # 비디오 다운로드
        video_url = "http://serre-lab.clps.brown.edu/wp-content/uploads/2013/10/hmdb51_org.rar"
        video_path = os.path.join(dataset_dir, "hmdb51_org.rar")
        
        if not os.path.exists(video_path):
            success = self.download_file(video_url, video_path, "HMDB-51 Videos (2 GB)")
            if not success:
                print("\n⚠️  자동 다운로드 실패. 수동으로 다운로드하세요:")
                print(f"   {video_url}")
                return False
        else:
            print(f"\n✅ 이미 다운로드됨: {video_path}")
        
        # 압축 해제
        extract_dir = os.path.join(dataset_dir, "videos")
        if not os.path.exists(extract_dir):
            self.extract_archive(video_path, dataset_dir)
        
        print("\n" + "="*80)
        print("✅ HMDB-51 다운로드 완료!")
        print("="*80)
        print(f"📁 위치: {dataset_dir}")
        return True
    
    def download_kinetics_instructions(self):
        """Kinetics 다운로드 방법 안내"""
        print("\n" + "="*80)
        print("📹 Kinetics-400 다운로드 방법")
        print("="*80)
        print("""
Kinetics는 YouTube 비디오로 구성되어 있어 별도 스크립트가 필요합니다.

방법 1: 공식 다운로드 스크립트 사용
--------------------------------------
git clone https://github.com/cvdfoundation/kinetics-dataset
cd kinetics-dataset
# 다운로드 (시간 오래 걸림, 일부 비디오 unavailable)
bash download.sh

방법 2: PyTorch Video 라이브러리 사용
--------------------------------------
pip install pytorchvideo

from pytorchvideo.data import Kinetics
dataset = Kinetics(
    data_path="datasets/kinetics400",
    clip_sampler=...,
    video_sampler=...
)

⚠️  주의사항:
- 전체 다운로드 시 450GB 이상 필요
- 일부 비디오는 YouTube에서 삭제되어 다운로드 불가
- 다운로드에 수일 소요될 수 있음

💡 추천: 작은 데이터셋(UCF-101, HMDB-51)으로 먼저 실험하세요!
""")
    
    def download_sample_subset(self):
        """빠른 테스트용 작은 서브셋 생성"""
        print("\n" + "="*80)
        print("🎯 테스트용 서브셋 준비")
        print("="*80)
        
        # sample_videos를 테스트 데이터셋으로 복사
        subset_dir = os.path.join(self.data_root, "test_subset")
        os.makedirs(subset_dir, exist_ok=True)
        
        import shutil
        sample_dir = "sample_videos"
        
        if os.path.exists(sample_dir):
            for video_file in os.listdir(sample_dir):
                if video_file.endswith('.mp4'):
                    src = os.path.join(sample_dir, video_file)
                    dst = os.path.join(subset_dir, video_file)
                    if not os.path.exists(dst):
                        shutil.copy2(src, dst)
                        print(f"   ✅ 복사: {video_file}")
        
        print(f"\n✅ 테스트 서브셋 준비 완료: {subset_dir}")
        return True


def main():
    """메인 함수"""
    print("\n" + "🎬 "*30)
    print("논문 실험용 데이터셋 다운로드")
    print("🎬 "*30)
    
    downloader = DatasetDownloader(data_root="datasets")
    
    print("\n" + "="*80)
    print("📋 다운로드 가능한 데이터셋")
    print("="*80)
    print("""
1. UCF-101 (추천) - 6.5 GB
   ✅ 자동 다운로드 가능
   ✅ 표준 벤치마크
   
2. HMDB-51 (추천) - 2 GB
   ✅ 자동 다운로드 가능
   ✅ 빠른 실험

3. Kinetics-400 - 450 GB
   ⚠️  수동 다운로드 필요
   ⚠️  시간 오래 걸림

4. Test Subset - 5 MB
   ✅ 즉시 사용 가능
   ✅ 빠른 프로토타이핑
""")
    
    while True:
        print("\n" + "="*80)
        print("선택하세요:")
        print("="*80)
        print("1. UCF-101 다운로드 (6.5 GB)")
        print("2. HMDB-51 다운로드 (2 GB)")
        print("3. Kinetics-400 다운로드 방법 보기")
        print("4. 테스트 서브셋 준비 (5 MB)")
        print("5. 종료")
        print("="*80)
        
        choice = input("\n번호 선택 (1-5): ").strip()
        
        if choice == '1':
            downloader.download_ucf101()
        elif choice == '2':
            downloader.download_hmdb51()
        elif choice == '3':
            downloader.download_kinetics_instructions()
        elif choice == '4':
            downloader.download_sample_subset()
        elif choice == '5':
            print("\n👋 종료합니다.")
            break
        else:
            print("\n❌ 잘못된 선택입니다. 1-5 중 선택하세요.")


if __name__ == "__main__":
    # 먼저 데이터셋 정보 출력
    from dataset_info import print_dataset_info
    print_dataset_info()
    
    # 다운로드 메뉴
    print("\n" + "="*80)
    print("💾 데이터셋 다운로드를 시작하시겠습니까?")
    print("="*80)
    response = input("시작하려면 'y' 입력: ").strip().lower()
    
    if response == 'y':
        main()
    else:
        print("\n📝 다운로드 명령어:")
        print("   python download_datasets.py")

