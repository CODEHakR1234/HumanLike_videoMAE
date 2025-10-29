"""
비디오 이해/행동 인식을 위한 공개 데이터셋 정보

VideoMAE 및 ST-Focus 실험에 적합한 데이터셋들
"""

DATASETS = {
    "UCF-101": {
        "description": "101개 행동 카테고리, 13,320개 비디오",
        "size": "~6.5 GB",
        "videos": 13320,
        "classes": 101,
        "duration": "평균 7초",
        "url": "https://www.crcv.ucf.edu/data/UCF101.php",
        "download_url": "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar",
        "paper": "UCF101: A Dataset of 101 Human Actions Classes From Videos in The Wild (2012)",
        "difficulty": "⭐⭐ (중간)",
        "recommended": True,
        "notes": "가장 많이 사용되는 벤치마크, 다운로드 쉬움"
    },
    
    "HMDB-51": {
        "description": "51개 행동 카테고리, 6,766개 비디오",
        "size": "~2 GB",
        "videos": 6766,
        "classes": 51,
        "duration": "평균 3초",
        "url": "https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/",
        "download_url": "http://serre-lab.clps.brown.edu/wp-content/uploads/2013/10/hmdb51_org.rar",
        "paper": "HMDB: A Large Video Database for Human Motion Recognition (2011)",
        "difficulty": "⭐ (쉬움)",
        "recommended": True,
        "notes": "작고 빠르게 실험 가능"
    },
    
    "Kinetics-400": {
        "description": "400개 행동 카테고리, ~240K 비디오",
        "size": "~450 GB",
        "videos": 240000,
        "classes": 400,
        "duration": "10초 클립",
        "url": "https://deepmind.com/research/open-source/kinetics",
        "download_url": "YouTube에서 다운로드 필요",
        "paper": "The Kinetics Human Action Video Dataset (2017)",
        "difficulty": "⭐⭐⭐⭐⭐ (매우 어려움)",
        "recommended": False,
        "notes": "표준 벤치마크이지만 매우 큼, YouTube 다운로드 필요"
    },
    
    "Something-Something V2": {
        "description": "174개 행동 카테고리, 220K 비디오",
        "size": "~20 GB",
        "videos": 220847,
        "classes": 174,
        "duration": "2-6초",
        "url": "https://developer.qualcomm.com/software/ai-datasets/something-something",
        "download_url": "등록 후 다운로드",
        "paper": "The Something Something Video Database for Learning and Evaluating Visual Common Sense (2017)",
        "difficulty": "⭐⭐⭐⭐ (어려움)",
        "recommended": True,
        "notes": "VideoMAE 논문에서 사용, 시간적 추론 중요"
    },
    
    "Diving-48": {
        "description": "48개 다이빙 동작, 18,000개 비디오",
        "size": "~2.5 GB",
        "videos": 18000,
        "classes": 48,
        "duration": "평균 3초",
        "url": "http://www.svcl.ucsd.edu/projects/resound/dataset.html",
        "download_url": "등록 후 다운로드",
        "paper": "Diving into Fine-Grained Action Recognition (2019)",
        "difficulty": "⭐⭐⭐ (중상)",
        "recommended": True,
        "notes": "Fine-grained 행동 인식, 비슷한 동작 구분"
    },
    
    "ActivityNet": {
        "description": "200개 행동 카테고리, 20K 비디오",
        "size": "~500 GB",
        "videos": 20000,
        "classes": 200,
        "duration": "평균 2분 (긴 비디오)",
        "url": "http://activity-net.org/",
        "download_url": "YouTube에서 다운로드",
        "paper": "ActivityNet: A Large-Scale Video Benchmark (2015)",
        "difficulty": "⭐⭐⭐⭐⭐ (매우 어려움)",
        "recommended": False,
        "notes": "긴 비디오, 시간적 행동 탐지"
    }
}


def print_dataset_info():
    """데이터셋 정보 출력"""
    print("\n" + "="*80)
    print("📊 비디오 행동 인식 데이터셋 정보")
    print("="*80)
    
    print("\n🎯 추천 데이터셋 (논문 실험용):\n")
    
    for name, info in DATASETS.items():
        if info["recommended"]:
            print(f"{'='*80}")
            print(f"📹 {name}")
            print(f"{'='*80}")
            print(f"설명: {info['description']}")
            print(f"크기: {info['size']}")
            print(f"비디오 수: {info['videos']:,}개")
            print(f"클래스 수: {info['classes']}개")
            print(f"평균 길이: {info['duration']}")
            print(f"난이도: {info['difficulty']}")
            print(f"논문: {info['paper']}")
            print(f"💡 참고: {info['notes']}")
            print(f"🔗 URL: {info['url']}")
            print()
    
    print("\n" + "="*80)
    print("💡 추천 순서:")
    print("="*80)
    print("1. HMDB-51 (2GB) - 빠른 프로토타이핑")
    print("2. UCF-101 (6.5GB) - 표준 벤치마크")
    print("3. Diving-48 (2.5GB) - Fine-grained 평가")
    print("4. Something-Something V2 (20GB) - 시간적 추론 평가")
    print("="*80)


if __name__ == "__main__":
    print_dataset_info()

