#!/usr/bin/env python3
"""
배치 테스트 스크립트: 보호사진/01 폴더의 모든 사진을 테스트하고 DeepFace로 검증
"""

import os
import sys
import json
import csv
import time
from pathlib import Path
from datetime import datetime
import requests
from PIL import Image
import io
import base64

# DeepFace import
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    print("⚠️  DeepFace 미설치. pip install deepface 실행 후 다시 시도하세요.")

# 설정
BACKEND_URL = "http://localhost:8000"
IMAGE_FOLDER = Path("/Users/wook/Desktop/deepfake/보호사진/01")
OUTPUT_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# 테스트 파라미터
TEST_PARAMS = {
    "epsilon": 0.10,
    "steps": 20,
    "use_photoguard": False,
    "target_cosine": 0.4,
    "loss_type": "cosine",
    "use_lpips": False,
    "use_smoothing": False,
}

def check_backend():
    """백엔드 서버 연결 확인"""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if resp.status_code == 200:
            data = resp.json()
            print(f"✓ 백엔드 연결 성공")
            print(f"  모델: {', '.join(data.get('face_models', []))}")
            return True
    except Exception as e:
        print(f"✗ 백엔드 연결 실패: {e}")
        return False

def deepface_verify(img1_path, img2_path, model_name="VGG-Face"):
    """DeepFace로 두 이미지 비교"""
    try:
        result = DeepFace.verify(
            img1_path=str(img1_path),
            img2_path=str(img2_path),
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
            "error": str(e)
        }

def protect_image(image_path):
    """백엔드 /protect 엔드포인트 호출"""
    try:
        with open(image_path, "rb") as f:
            files = {"file": f}
            resp = requests.post(
                f"{BACKEND_URL}/protect",
                files=files,
                data=TEST_PARAMS,
                timeout=60
            )

        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"

        result = resp.json()

        # Base64 이미지를 파일로 저장
        protected_b64 = result["protected_image_base64"]
        protected_img = Image.open(io.BytesIO(base64.b64decode(protected_b64)))

        return protected_img, None
    except Exception as e:
        return None, str(e)

def test_single_image(image_path):
    """단일 이미지 테스트"""
    print(f"\n📸 테스트: {image_path.name}")

    # 1) 백엔드로 보호 적용
    print("  → 보호 적용 중...", end=" ", flush=True)
    start_time = time.time()
    protected_img, error = protect_image(image_path)
    elapsed = time.time() - start_time

    if protected_img is None:
        print(f"✗ 실패: {error}")
        return {
            "filename": image_path.name,
            "status": "failed",
            "error": error,
            "elapsed_sec": elapsed
        }

    print(f"✓ 완료 ({elapsed:.1f}초)")

    # 보호된 이미지 임시 저장
    protected_path = OUTPUT_DIR / f"temp_{image_path.stem}_protected.jpg"
    protected_img.save(protected_path)

    # 2) DeepFace 검증
    result = {
        "filename": image_path.name,
        "status": "success",
        "elapsed_sec": round(elapsed, 2),
        "deepface": {}
    }

    if DEEPFACE_AVAILABLE:
        print("  → DeepFace 검증 중...", end=" ", flush=True)

        for model_name in ["VGG-Face", "ArcFace", "FaceNet"]:
            print(f"{model_name}...", end=" ", flush=True)
            verify_result = deepface_verify(image_path, protected_path, model_name)
            result["deepface"][model_name] = verify_result

            if verify_result.get("verified") is False:
                print(f"✓ 인식 실패", end=" ")
            elif verify_result.get("verified") is True:
                print(f"✗ 인식 성공", end=" ")
            else:
                print(f"? 오류", end=" ")

        print()

    # 임시 파일 삭제
    protected_path.unlink()

    return result

def main():
    print("=" * 60)
    print("🚀 배치 테스트 시작")
    print("=" * 60)

    # 백엔드 확인
    if not check_backend():
        print("\n❌ 백엔드 서버가 꺼져있습니다.")
        print("다음 명령으로 시작하세요:")
        print("cd /Users/wook/Desktop/deepfake/backend && source venv/bin/activate")
        print("uvicorn app.main:app --reload --port 8000")
        return

    # 이미지 파일 목록
    image_files = sorted([
        f for f in IMAGE_FOLDER.iterdir()
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp']
    ])

    if not image_files:
        print(f"\n❌ {IMAGE_FOLDER}에서 이미지를 찾을 수 없습니다.")
        return

    print(f"\n📁 테스트 이미지: {len(image_files)}개")
    for img in image_files:
        print(f"   - {img.name}")

    print(f"\n⚙️  테스트 파라미터:")
    for key, value in TEST_PARAMS.items():
        print(f"   - {key}: {value}")

    # 테스트 실행
    results = []
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}]", end=" ")
        result = test_single_image(image_path)
        results.append(result)

    # 결과 저장
    print("\n" + "=" * 60)
    print("📊 결과 저장 중...")

    # JSON 저장
    json_path = OUTPUT_DIR / f"batch_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"✓ JSON: {json_path}")

    # CSV 저장 (간단한 형태)
    csv_path = OUTPUT_DIR / f"batch_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["파일명", "상태", "소요시간(초)", "VGG-Face 인식", "ArcFace 인식", "FaceNet 인식"])

        for result in results:
            if result["status"] == "failed":
                writer.writerow([
                    result["filename"],
                    "실패",
                    result.get("elapsed_sec", "?"),
                    "오류",
                    "오류",
                    "오류"
                ])
            else:
                row = [result["filename"], "성공", result["elapsed_sec"]]
                for model in ["VGG-Face", "ArcFace", "FaceNet"]:
                    model_result = result["deepface"].get(model, {})
                    verified = model_result.get("verified")
                    if verified is False:
                        row.append("❌ 실패")
                    elif verified is True:
                        row.append("⚠️  성공")
                    else:
                        row.append("? 오류")
                writer.writerow(row)
    print(f"✓ CSV: {csv_path}")

    # 통계
    print("\n" + "=" * 60)
    print("📈 통계")
    print("=" * 60)

    success_count = sum(1 for r in results if r["status"] == "success")
    failed_count = len(results) - success_count

    print(f"총 테스트: {len(results)}개")
    print(f"  ✓ 성공: {success_count}개")
    print(f"  ✗ 실패: {failed_count}개")

    if DEEPFACE_AVAILABLE:
        print("\nDeepFace 인식 결과 (모든 모델):")
        for model in ["VGG-Face", "ArcFace", "FaceNet"]:
            fail_count = sum(
                1 for r in results
                if r["status"] == "success"
                and r["deepface"].get(model, {}).get("verified") is False
            )
            print(f"  {model}: {fail_count}/{success_count} 인식 실패 ✓")

    print("\n✅ 테스트 완료!")
    print(f"결과 폴더: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
