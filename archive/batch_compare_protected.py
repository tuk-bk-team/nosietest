#!/usr/bin/env python3
"""
보호된 사진들을 원본과 비교: 각 보호된 사진이 원본과 같은 사람으로 인식되는지 확인
"""

import os
import json
import csv
from pathlib import Path
from datetime import datetime
import requests
from PIL import Image

# 설정
BACKEND_URL = "http://localhost:8000"
IMAGE_FOLDER = Path("/Users/wook/Desktop/deepfake/보호사진/01")
OUTPUT_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# 원본 이미지 (jyh1.jpg 고정)
ORIGINAL_IMAGE = IMAGE_FOLDER / "jyh1.jpg"
THRESHOLD = 0.5

def check_backend():
    """백엔드 서버 연결 확인"""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            print(f"✓ 백엔드 연결 성공")
            print(f"  모델: {', '.join(data.get('face_models', []))}")
            return True
    except Exception as e:
        print(f"✗ 백엔드 연결 실패: {e}")
        return False

def verify_images(original_path, candidate_path, threshold=0.5):
    """두 이미지 비교: 원본 vs 보호된 사진"""
    try:
        with open(original_path, "rb") as f1, open(candidate_path, "rb") as f2:
            files = {
                "original_file": f1,
                "candidate_file": f2
            }
            data = {"threshold": threshold}

            resp = requests.post(
                f"{BACKEND_URL}/verify",
                files=files,
                data=data,
                timeout=30
            )

        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"

        return resp.json(), None
    except Exception as e:
        return None, str(e)

def main():
    print("=" * 80)
    print("🔍 보호된 사진 비교 분석")
    print("=" * 80)

    # 백엔드 확인
    if not check_backend():
        print("\n❌ 백엔드 서버가 꺼져있습니다.")
        return

    # 원본 이미지 확인
    if not ORIGINAL_IMAGE.exists():
        print(f"\n❌ 원본 이미지를 찾을 수 없습니다: {ORIGINAL_IMAGE}")
        return

    print(f"\n📸 원본 이미지: {ORIGINAL_IMAGE.name}")
    print(f"🔑 임계값 (threshold): {THRESHOLD}")
    print(f"   - 코사인 유사도 < {THRESHOLD} = 얼굴인식 실패 (보호 성공) ✓")
    print(f"   - 코사인 유사도 >= {THRESHOLD} = 얼굴인식 성공 (보호 실패) ✗")

    # 보호된 사진 찾기 (protected_*.png 또는 protected_*.jpg)
    protected_files = sorted([
        f for f in IMAGE_FOLDER.iterdir()
        if f.name.startswith("protected_") and f.suffix.lower() in ['.png', '.jpg', '.jpeg']
    ])

    if not protected_files:
        print(f"\n❌ 보호된 이미지를 찾을 수 없습니다 (protected_*.png)")
        return

    print(f"\n📁 보호된 이미지: {len(protected_files)}개")
    for img in protected_files:
        print(f"   - {img.name}")

    # 테스트 실행
    print(f"\n" + "=" * 80)
    print("🧪 검증 시작")
    print("=" * 80)

    results = []

    for i, protected_path in enumerate(protected_files, 1):
        print(f"\n[{i}/{len(protected_files)}] {protected_path.name}")
        print(f"  → 비교 중...", end=" ", flush=True)

        verify_result, error = verify_images(ORIGINAL_IMAGE, protected_path, THRESHOLD)

        if error:
            print(f"✗ 오류: {error}")
            result = {
                "filename": protected_path.name,
                "status": "error",
                "error": error
            }
        else:
            cosine = verify_result.get("cosine", {})
            success_per_model = verify_result.get("success_per_model", {})
            overall_success = verify_result.get("success", False)

            # 결과 출력
            if overall_success:
                print(f"✗ 얼굴인식 성공 (보호 실패)")
            else:
                print(f"✓ 얼굴인식 실패 (보호 성공)")

            # 각 모델별 코사인 유사도
            for model_name, cosine_val in cosine.items():
                is_success = success_per_model.get(model_name, False)
                status = "❌ 인식됨" if is_success else "✓ 미인식"
                print(f"     {model_name}: {cosine_val:.4f} {status}")

            result = {
                "filename": protected_path.name,
                "status": "success",
                "cosine": cosine,
                "success_per_model": success_per_model,
                "overall_success": overall_success,
                "threshold": THRESHOLD
            }

        results.append(result)

    # 결과 저장
    print(f"\n" + "=" * 80)
    print("📊 결과 저장 중...")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # JSON 저장
    json_path = OUTPUT_DIR / f"comparison_{timestamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "original": ORIGINAL_IMAGE.name,
            "threshold": THRESHOLD,
            "results": results
        }, f, indent=2, ensure_ascii=False)
    print(f"✓ JSON: {json_path}")

    # CSV 저장
    csv_path = OUTPUT_DIR / f"comparison_{timestamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "보호된 사진",
            "FaceNet-VGGFace2",
            "FaceNet-CASIA",
            "전체 결과",
            "평가"
        ])

        for result in results:
            if result["status"] == "error":
                writer.writerow([
                    result["filename"],
                    "오류",
                    "오류",
                    "오류",
                    "실패"
                ])
            else:
                cosine = result.get("cosine", {})
                success_per_model = result.get("success_per_model", {})
                overall_success = result.get("overall_success", False)

                # 모델별 결과
                model_list = list(cosine.keys())
                model1_name = model_list[0] if len(model_list) > 0 else "Unknown"
                model2_name = model_list[1] if len(model_list) > 1 else "Unknown"

                model1_cosine = cosine.get(model1_name, "-")
                model2_cosine = cosine.get(model2_name, "-")

                model1_str = f"{model1_cosine:.4f}" if isinstance(model1_cosine, float) else model1_cosine
                model2_str = f"{model2_cosine:.4f}" if isinstance(model2_cosine, float) else model2_cosine

                # 전체 결과
                if overall_success:
                    overall_str = "❌ 인식됨"
                    evaluation = "보호 실패"
                else:
                    overall_str = "✓ 미인식"
                    evaluation = "보호 성공"

                writer.writerow([
                    result["filename"],
                    model1_str,
                    model2_str,
                    overall_str,
                    evaluation
                ])
    print(f"✓ CSV: {csv_path}")

    # 통계
    print(f"\n" + "=" * 80)
    print("📈 통계")
    print("=" * 80)

    success_count = sum(
        1 for r in results
        if r["status"] == "success" and not r.get("overall_success", False)
    )
    fail_count = sum(
        1 for r in results
        if r["status"] == "success" and r.get("overall_success", False)
    )
    error_count = sum(1 for r in results if r["status"] == "error")

    print(f"총 테스트: {len(results)}개")
    print(f"  ✓ 보호 성공 (얼굴인식 실패): {success_count}개")
    print(f"  ✗ 보호 실패 (얼굴인식 됨): {fail_count}개")
    print(f"  ⚠️  오류: {error_count}개")

    if success_count == len([r for r in results if r["status"] == "success"]):
        print("\n🎉 모든 보호된 사진에서 얼굴인식이 성공적으로 차단되었습니다!")
    elif success_count == 0:
        print("\n⚠️  모든 보호된 사진에서 얼굴인식이 차단되지 않았습니다.")
    else:
        total_success = len([r for r in results if r["status"] == "success"])
        print(f"\n⚠️  {success_count}/{total_success}개 사진에서만 보호가 작동했습니다.")

    print("\n✅ 분석 완료!")
    print(f"결과 폴더: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
