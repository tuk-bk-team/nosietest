#!/usr/bin/env python3
"""
Phase 1-7 보호 사진을 백엔드 /verify로 테스트
현재 모델들(VGG-Face, ArcFace 등)의 성공/실패 확인
"""

import requests
import json
from pathlib import Path
from datetime import datetime

BACKEND_URL = "http://localhost:8000"
PROTECTED_DIR = Path("/Users/wook/Desktop/deepfake/보호사진")
ORIGINAL_IMAGE = PROTECTED_DIR / "original.jpg"
TEST_RESULTS_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
TEST_RESULTS_DIR.mkdir(exist_ok=True)

print("=" * 100)
print("🚀 Phase 1-7 보호 사진 검증 (현재 모델들)")
print("=" * 100)

results = {}

for phase in range(1, 8):
    phase_dir = PROTECTED_DIR / f"{phase:02d}"
    if not phase_dir.exists():
        continue

    # 이미지 찾기
    image_files = list(phase_dir.glob("*.bmp")) + list(phase_dir.glob("*.png"))
    if not image_files:
        continue

    protected_path = image_files[0]

    print(f"\n📸 Phase {phase}: {protected_path.name}")

    try:
        # /verify 엔드포인트 호출
        with open(ORIGINAL_IMAGE, "rb") as f1, open(protected_path, "rb") as f2:
            files = {
                "original_file": f1,
                "candidate_file": f2
            }
            data = {
                "threshold": 0.5,
                "include_deepface": True
            }

            resp = requests.post(
                f"{BACKEND_URL}/verify",
                files=files,
                data=data,
                timeout=60
            )

        if resp.status_code != 200:
            print(f"  ✗ HTTP {resp.status_code}")
            results[f"Phase{phase}"] = {"error": f"HTTP {resp.status_code}"}
            continue

        result = resp.json()

        # FaceNet 결과
        cosine = result.get("cosine", {})
        success_per_model = result.get("success_per_model", {})

        print(f"  📊 FaceNet:")
        facenet_success_count = 0
        for model_name, cos_val in cosine.items():
            is_success = success_per_model.get(model_name, False)
            status = "✓ 미인식" if is_success else "❌ 인식됨"
            print(f"     {model_name}: {cos_val:.4f} {status}")
            if is_success:
                facenet_success_count += 1

        # DeepFace 결과
        deepface = result.get("deepface", {})
        if deepface:
            print(f"  🔍 DeepFace:")
            vgg_face = deepface.get("VGG-Face", {})
            arcface = deepface.get("ArcFace", {})

            if vgg_face:
                vgg_dist = vgg_face.get("distance", "?")
                vgg_verified = vgg_face.get("verified", True)
                vgg_status = "✓ 미인식" if not vgg_verified else "❌ 인식됨"
                vgg_dist_str = f"{vgg_dist:.4f}" if isinstance(vgg_dist, (int, float)) else str(vgg_dist)
                print(f"     VGG-Face: {vgg_dist_str} {vgg_status}")

            if arcface:
                arc_dist = arcface.get("distance", "?")
                arc_verified = arcface.get("verified", True)
                arc_status = "✓ 미인식" if not arc_verified else "❌ 인식됨"
                arc_dist_str = f"{arc_dist:.4f}" if isinstance(arc_dist, (int, float)) else str(arc_dist)
                print(f"     ArcFace:  {arc_dist_str} {arc_status}")

                if not arc_verified:
                    print(f"     🎉 ArcFace 성공!")

        results[f"Phase{phase}"] = {
            "facenet": cosine,
            "facenet_success": success_per_model,
            "deepface": deepface
        }

    except Exception as e:
        print(f"  ✗ 오류: {str(e)[:100]}")
        results[f"Phase{phase}"] = {"error": str(e)[:100]}

# 결과 저장
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
result_file = TEST_RESULTS_DIR / f"phase_verification_{timestamp}.json"

with open(result_file, "w", encoding="utf-8") as f:
    json.dump({
        "timestamp": timestamp,
        "results": results
    }, f, indent=2, ensure_ascii=False)

print(f"\n✓ 결과 저장: {result_file}")

# 요약
print("\n" + "=" * 100)
print("📊 요약")
print("=" * 100)

arcface_success = 0
total_phases = 0

for phase_key, data in results.items():
    if "error" not in data:
        total_phases += 1
        deepface = data.get("deepface", {})
        if deepface:
            arcface = deepface.get("ArcFace", {})
            if arcface and not arcface.get("verified", True):
                arcface_success += 1

print(f"\n🔹 ArcFace 방어 성공: {arcface_success}/{total_phases}")
if arcface_success > 0:
    print(f"   🎉 우리의 보호 기술이 ArcFace를 성공적으로 우회했습니다!")
else:
    print(f"   ⚠️  아직도 모든 Phase에서 ArcFace에 인식됩니다.")
    print(f"   원인: 파일 저장/로드 시 perturbation 손실")

