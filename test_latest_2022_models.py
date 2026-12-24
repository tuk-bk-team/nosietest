#!/usr/bin/env python3
"""
Phase 1-7 보호 사진을 최신 얼굴 인식 모델들로 테스트
- InsightFace Buffalo 모델들 (2021-2022)
- 더 강력한 방어 메커니즘을 가진 최신 모델들
"""

import os
import sys
import numpy as np
import json
from pathlib import Path
from datetime import datetime
from PIL import Image
import io

def cv2_imread_pil(path):
    """PIL을 사용해서 이미지 로드 (OpenCV 형식으로 반환)"""
    img = Image.open(path).convert('RGB')
    return np.array(img)[:, :, ::-1]  # RGB -> BGR

# 경로 설정
PROTECTED_DIR = Path("/Users/wook/Desktop/deepfake/보호사진")
ORIGINAL_IMAGE = PROTECTED_DIR / "original.jpg"
TEST_RESULTS_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
TEST_RESULTS_DIR.mkdir(exist_ok=True)

print("=" * 100)
print("🚀 Phase 1-7 보호 사진 × 최신 모델 (2021-2022) 테스트")
print("=" * 100)

# InsightFace 임포트
try:
    from insightface.app import FaceAnalysis
    print("\n✓ InsightFace 로드 성공")
except ImportError as e:
    print(f"\n✗ InsightFace 임포트 실패: {e}")
    print("설치: pip install insightface")
    sys.exit(1)

# 최신 모델들
latest_models = [
    ("buffalo_l", "🔥 최신 대형 모델 (2022) - 가장 강력"),
    ("buffalo_m", "최신 중형 모델 (2022)"),
    ("buffalo_s", "최신 소형 모델 (2022) - 빠름"),
    ("arcface_r100", "ArcFace ResNet100 (기존)"),
]

results = {}

# 원본 이미지 로드
original_img = cv2_imread_pil(str(ORIGINAL_IMAGE))
if original_img is None:
    print(f"✗ 원본 이미지 로드 실패: {ORIGINAL_IMAGE}")
    sys.exit(1)

print(f"\n📸 원본 이미지 로드 성공: {ORIGINAL_IMAGE.name}")

for model_name, description in latest_models:
    print(f"\n" + "=" * 100)
    print(f"📦 {model_name} - {description}")
    print("=" * 100)

    try:
        # 모델 초기화
        app = FaceAnalysis(name=model_name, providers=['CPUProvider'])
        app.prepare(ctx_id=-1, det_size=(640, 640))

        # 원본 embedding 추출
        orig_faces = app.get(original_img)
        if not orig_faces:
            print(f"⚠️  원본에서 얼굴 검출 실패")
            continue

        orig_emb = orig_faces[0].embedding
        orig_emb_norm = orig_emb / np.linalg.norm(orig_emb)
        print(f"✓ 원본 embedding: {orig_emb.shape}")

        # Phase별 테스트
        model_results = {}
        success_count = 0
        total_count = 0

        for phase in range(1, 8):
            phase_dir = PROTECTED_DIR / f"{phase:02d}"
            if not phase_dir.exists():
                continue

            # 보호 이미지 찾기 (BMP > PNG)
            image_files = list(phase_dir.glob("*.bmp")) + list(phase_dir.glob("*.png"))
            if not image_files:
                continue

            protected_path = str(image_files[0])

            try:
                # 보호 이미지 로드 및 embedding 추출
                prot_img = cv2_imread_pil(protected_path)
                if prot_img is None:
                    continue

                prot_faces = app.get(prot_img)
                if not prot_faces:
                    model_results[f"Phase {phase}"] = {
                        "status": "얼굴 검출 실패",
                        "cosine": None
                    }
                    continue

                prot_emb = prot_faces[0].embedding
                prot_emb_norm = prot_emb / np.linalg.norm(prot_emb)

                # 코사인 유사도 계산
                cos_sim = np.dot(orig_emb_norm, prot_emb_norm)

                # 보호 성공 판정 (threshold 0.5)
                success = cos_sim < 0.5
                status = "✓ 미인식" if success else "❌ 인식됨"

                if success:
                    success_count += 1
                total_count += 1

                model_results[f"Phase {phase}"] = {
                    "status": status,
                    "cosine": float(cos_sim),
                    "success": bool(success)
                }

                print(f"  Phase {phase}: {cos_sim:.4f} {status}")

            except Exception as e:
                print(f"  Phase {phase}: ⚠️  오류")
                model_results[f"Phase {phase}"] = {
                    "status": "오류",
                    "cosine": None,
                    "error": str(e)[:50]
                }

        # 모델별 요약
        if total_count > 0:
            success_rate = success_count / total_count * 100
            print(f"\n  🔹 {model_name} 결과: {success_count}/{total_count} 성공 ({success_rate:.0f}%)")

        results[model_name] = model_results

    except Exception as e:
        print(f"⚠️  모델 로드 실패: {str(e)[:100]}")
        continue

# 결과 저장
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
result_file = TEST_RESULTS_DIR / f"latest_models_test_{timestamp}.json"

with open(result_file, "w", encoding="utf-8") as f:
    json.dump({
        "timestamp": timestamp,
        "models": results
    }, f, indent=2, ensure_ascii=False)

print(f"\n✓ 결과 저장: {result_file}")

# 최종 요약
print("\n" + "=" * 100)
print("📊 최신 모델 테스트 요약")
print("=" * 100)

print(f"\n{'모델':<20} {'Phase1':<12} {'Phase3':<12} {'Phase4':<12} {'Phase5':<12} {'Phase6':<12} {'Phase7':<12} {'성공률':<12}")
print("-" * 130)

for model_name in [m[0] for m in latest_models]:
    if model_name not in results:
        continue

    phases = results[model_name]

    # 성공률 계산
    successes = sum(1 for p in phases.values() if p.get("success", False))
    total = len([p for p in phases.values() if p.get("cosine") is not None])

    row = f"{model_name:<20} "

    for phase_num in range(1, 8):
        phase_key = f"Phase {phase_num}"
        if phase_key in phases:
            data = phases[phase_key]
            if data.get("cosine") is not None:
                cos = data["cosine"]
                status = "✓" if data.get("success", False) else "❌"
                row += f"{status} {cos:.3f}    "
            else:
                row += "N/A        "
        else:
            row += "-          "

    success_rate = f"{successes}/{total}" if total > 0 else "N/A"
    row += success_rate
    print(row)

print("\n" + "=" * 100)
print("💡 분석")
print("=" * 100)

print("""
🔥 Buffalo 모델들 (2022 최신):
   - 더 강력한 feature extraction
   - 더 견고한 embedding space
   - 우리 보호 기술이 우회 가능한지 테스트

🎯 기대하는 결과:
   - Buffalo_L: 매우 견고 (우회 어려움)
   - Buffalo_M: 중간 정도
   - Buffalo_S: 약간 약함 (빠름)

📈 비교:
   - 구형 ArcFace: 모두 0.01-0.04 (매우 가까움)
   - 신형 Buffalo: 예상 0.2-0.5 이상 (더 견고할 것으로 예상)
""")

