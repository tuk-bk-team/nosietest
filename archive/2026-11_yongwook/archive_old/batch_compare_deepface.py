#!/usr/bin/env python3
"""
DeepFace로 보호된 사진들 비교: 원본 vs 보호된 사진들
다양한 모델(VGG-Face, ArcFace, FaceNet) 사용
"""

import json
import csv
from pathlib import Path
from datetime import datetime

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False

# 설정
IMAGE_FOLDER = Path("/Users/wook/Desktop/deepfake/보호사진/01")
OUTPUT_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# 원본 이미지
ORIGINAL_IMAGE = IMAGE_FOLDER / "jyh1.jpg"

# 테스트할 DeepFace 모델들
DEEPFACE_MODELS = ["VGG-Face", "ArcFace", "FaceNet"]

def verify_with_deepface(original_path, candidate_path, model_name):
    """DeepFace로 두 이미지 비교"""
    try:
        result = DeepFace.verify(
            img1_path=str(original_path),
            img2_path=str(candidate_path),
            model_name=model_name,
            enforce_detection=False,
            distance_metric="cosine"
        )

        return {
            "verified": result["verified"],
            "distance": float(result["distance"]),
            "threshold": float(result["threshold"]),
            "model": model_name
        }
    except Exception as e:
        return {
            "verified": None,
            "distance": None,
            "threshold": None,
            "error": str(e),
            "model": model_name
        }

def main():
    print("=" * 90)
    print("🔍 DeepFace로 보호된 사진 비교 분석")
    print("=" * 90)

    # DeepFace 확인
    if not DEEPFACE_AVAILABLE:
        print("\n❌ DeepFace가 설치되지 않았습니다.")
        print("설치 명령: pip install deepface")
        return

    # 원본 이미지 확인
    if not ORIGINAL_IMAGE.exists():
        print(f"\n❌ 원본 이미지를 찾을 수 없습니다: {ORIGINAL_IMAGE}")
        return

    print(f"\n📸 원본 이미지: {ORIGINAL_IMAGE.name}")
    print(f"🔑 테스트 모델: {', '.join(DEEPFACE_MODELS)}")
    print(f"📐 메트릭: cosine distance")
    print(f"   - distance < threshold = 같은 사람 (얼굴인식 성공) ✗")
    print(f"   - distance >= threshold = 다른 사람 (얼굴인식 실패) ✓")

    # 보호된 사진 찾기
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
    print(f"\n" + "=" * 90)
    print("🧪 검증 시작 (이 과정은 시간이 걸릴 수 있습니다...)")
    print("=" * 90)

    results = []

    for i, protected_path in enumerate(protected_files, 1):
        print(f"\n[{i}/{len(protected_files)}] {protected_path.name}")

        file_results = {
            "filename": protected_path.name,
            "models": {}
        }

        for model_name in DEEPFACE_MODELS:
            print(f"  → {model_name}...", end=" ", flush=True)

            verify_result = verify_with_deepface(ORIGINAL_IMAGE, protected_path, model_name)

            if verify_result.get("error"):
                print(f"⚠️  오류: {verify_result['error'][:30]}")
                file_results["models"][model_name] = {
                    "verified": None,
                    "distance": None,
                    "error": verify_result["error"]
                }
            else:
                verified = verify_result.get("verified", False)
                distance = verify_result.get("distance", None)
                threshold = verify_result.get("threshold", None)

                if verified:
                    print(f"❌ 인식됨 (dist: {distance:.4f})")
                else:
                    print(f"✓ 미인식 (dist: {distance:.4f})")

                file_results["models"][model_name] = {
                    "verified": verified,
                    "distance": distance,
                    "threshold": threshold
                }

        results.append(file_results)

    # 결과 저장
    print(f"\n" + "=" * 90)
    print("📊 결과 저장 중...")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # JSON 저장
    json_path = OUTPUT_DIR / f"deepface_comparison_{timestamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "original": ORIGINAL_IMAGE.name,
            "models": DEEPFACE_MODELS,
            "results": results
        }, f, indent=2, ensure_ascii=False)
    print(f"✓ JSON: {json_path}")

    # CSV 저장
    csv_path = OUTPUT_DIR / f"deepface_comparison_{timestamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # 헤더 생성
        header = ["보호된 사진"]
        for model in DEEPFACE_MODELS:
            header.append(f"{model} (거리)")
            header.append(f"{model} (결과)")
        header.append("전체 평가")
        writer.writerow(header)

        # 데이터 행
        for result in results:
            row = [result["filename"]]
            all_failed = True  # 모든 모델에서 인식 실패했는지 확인

            for model in DEEPFACE_MODELS:
                model_result = result["models"].get(model, {})
                verified = model_result.get("verified")
                distance = model_result.get("distance")
                error = model_result.get("error")

                if error:
                    row.append("오류")
                    row.append("오류")
                    all_failed = False
                elif verified is None:
                    row.append("-")
                    row.append("-")
                    all_failed = False
                else:
                    distance_str = f"{distance:.4f}" if isinstance(distance, float) else "-"
                    result_str = "❌ 인식됨" if verified else "✓ 미인식"
                    row.append(distance_str)
                    row.append(result_str)

                    if verified:  # 인식됨 = 보호 실패
                        all_failed = False

            # 전체 평가
            if all_failed or all(
                not result["models"].get(m, {}).get("verified", True)
                for m in DEEPFACE_MODELS
            ):
                evaluation = "✅ 보호 성공"
            else:
                evaluation = "❌ 보호 실패"

            row.append(evaluation)
            writer.writerow(row)

    print(f"✓ CSV: {csv_path}")

    # 통계
    print(f"\n" + "=" * 90)
    print("📈 통계")
    print("=" * 90)

    for model in DEEPFACE_MODELS:
        fail_count = 0
        success_count = 0
        error_count = 0

        for result in results:
            model_result = result["models"].get(model, {})
            verified = model_result.get("verified")

            if verified is None:
                error_count += 1
            elif not verified:
                fail_count += 1
            else:
                success_count += 1

        total = len(results)
        print(f"\n{model}:")
        print(f"  ✓ 인식 실패 (보호 성공): {fail_count}/{total}")
        print(f"  ❌ 인식 성공 (보호 실패): {success_count}/{total}")
        if error_count > 0:
            print(f"  ⚠️  오류: {error_count}/{total}")

    # 전체 평가
    print(f"\n" + "-" * 90)
    all_protected = all(
        all(
            not result["models"].get(m, {}).get("verified", True)
            for m in DEEPFACE_MODELS
        )
        for result in results
    )

    if all_protected:
        print("🎉 모든 보호된 사진에서 모든 DeepFace 모델이 얼굴인식에 실패했습니다!")
    else:
        print("⚠️  일부 사진에서는 DeepFace 모델이 얼굴을 인식했습니다.")

    print("\n✅ 분석 완료!")
    print(f"결과 폴더: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
