#!/bin/bash
# ST-Focus 데모 실행 스크립트

echo "========================================"
echo "🎬 ST-Focus 데모 실행"
echo "========================================"
echo ""

# 1. PyTorch 설치 확인
echo "1️⃣  PyTorch 설치 확인 중..."
python3 -c "import torch; print('✅ PyTorch 설치됨:', torch.__version__)" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ PyTorch가 설치되어 있지 않습니다."
    echo ""
    echo "설치 방법:"
    echo "  pip3 install torch torchvision opencv-python Pillow matplotlib"
    echo ""
    echo "상세 가이드: INSTALL.md 참조"
    exit 1
fi

# 2. 샘플 비디오 확인
echo ""
echo "2️⃣  샘플 비디오 확인 중..."
if [ ! -d "sample_videos" ] || [ -z "$(ls -A sample_videos/*.mp4 2>/dev/null)" ]; then
    echo "⚠️  샘플 비디오가 없습니다. 다운로드 중..."
    python3 download_sample_video.py
    if [ $? -ne 0 ]; then
        echo "❌ 샘플 비디오 다운로드 실패"
        exit 1
    fi
else
    echo "✅ 샘플 비디오 발견"
    ls sample_videos/*.mp4
fi

# 3. 데모 실행
echo ""
echo "3️⃣  ST-Focus 데모 실행 중..."
echo "========================================"
echo ""

python3 demo_real_video.py --video sample_videos/walking.mp4 --frames 16

# 4. 결과 확인
echo ""
echo "========================================"
echo "✅ 완료!"
echo "========================================"
echo ""
echo "📊 생성된 파일:"
if [ -f "output/st_focus_result.png" ]; then
    echo "  ✅ output/st_focus_result.png"
fi
if [ -f "output/statistics.txt" ]; then
    echo "  ✅ output/statistics.txt"
fi
if [ -d "output/original" ]; then
    echo "  ✅ output/original/ (프레임 이미지)"
fi

echo ""
echo "🖼️  시각화 결과를 보려면:"
echo "  open output/st_focus_result.png  # macOS"
echo "  xdg-open output/st_focus_result.png  # Linux"
echo ""

