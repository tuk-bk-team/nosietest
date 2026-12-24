#!/usr/bin/env python3
"""
배치 테스트 스크립트: FaceNet 기반 검증 (백엔드 /verify 사용)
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
        resp = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            print(f"✓ 백엔드 연결 성공")
            print(f"  모델: {', '.join(data.get('face_models', []))}")
            return True
    except Exception as e:
        print(f"✗ 백엔드 연결 실패: {e}")
        return False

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

        # 메트릭 정보 추출
        metrics = result.get("metrics", {})

        return protected_img, metrics, None
    except Exception as e:
        return None, None, str(e)

def verify_images(original_path, protected_path):
    """백엔드 /verify 엔드포인트로 검증"""
    try:
        with open(original_path, "rb") as f1, open(protected_path, "rb") as f2:
            files = {
                "original_file": f1,
                "candidate_file": f2
            }
            data = {"threshold": 0.5}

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

def test_single_image(image_path):
    """단일 이미지 테스트"""
    print(f"\n📸 테스트: {image_path.name}")

    # 1) 백엔드로 보호 적용
    print("  → 보호 적용 중...", end=" ", flush=True)
    start_time = time.time()
    protected_img, metrics, error = protect_image(image_path)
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

    # 2) FaceNet 검증 (백엔드 /verify 사용)
    print("  → FaceNet 검증 중...", end=" ", flush=True)
    verify_result, verify_error = verify_images(image_path, protected_path)

    result = {
        "filename": image_path.name,
        "status": "success",
        "elapsed_sec": round(elapsed, 2),
        "metrics": metrics,
        "verify": {}
    }

    if verify_result:
        # 각 모델별 결과
        cosine_after = verify_result.get("cosine", {})
        success_per_model = verify_result.get("success_per_model", {})

        result["verify"] = {
            "cosine": cosine_after,
            "success_per_model": success_per_model,
            "overall_success": verify_result.get("success", False)
        }

        # 성공 여부 표시
        if verify_result.get("success"):
            print(f"✗ 인식 성공 (실패)")
        else:
            print(f"✓ 인식 실패 (성공)")

        # 코사인 유사도 표시
        for model, cosine in cosine_after.items():
            print(f"    {model}: {cosine:.3f}", end="")
            if success_per_model.get(model):
                print(" (⚠️ 인식됨)", end="")
            else:
                print(" (✓ 미인식)", end="")
            print()
    else:
        print(f"✗ 검증 오류: {verify_error}")

    # 임시 파일 삭제
    protected_path.unlink()

    return result

def main():
    print("=" * 70)
    print("🚀 배치 테스트 시작 (FaceNet 기반 검증)")
    print("=" * 70)

    # 백엔드 확인
    if not check_backend():
        print("\n❌ 백엔드 서버가 꺼져있습니다.")
        print("다음 명령으로 시작하세요:")
        print("cd /Users/wook/Desktop/deepfake/backend && source venv/bin/activate")
        print("uvicorn app.main:app --reload --port 8000")
        return

    # 이미지 파일 목록 (원본만)
    all_files = sorted([
        f for f in IMAGE_FOLDER.iterdir()
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp']
    ])

    # "protected_"로 시작하지 않는 파일만 (원본만)
    image_files = [f for f in all_files if not f.name.startswith("protected_")]

    if not image_files:
        print(f"\n❌ {IMAGE_FOLDER}에서 원본 이미지를 찾을 수 없습니다.")
        print(f"참고: protected_로 시작하는 파일은 제외됩니다.")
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
    print("\n" + "=" * 70)
    print("📊 결과 저장 중...")

    # JSON 저장
    json_path = OUTPUT_DIR / f"facenet_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"✓ JSON: {json_path}")

    # CSV 저장
    csv_path = OUTPUT_DIR / f"facenet_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "파일명", "상태", "소요시간(초)",
            "보호전_코사인", "보호후_코사인",
            "인식_성공여부", "최종_결과"
        ])

        for result in results:
            if result["status"] == "failed":
                writer.writerow([
                    result["filename"],
                    "실패",
                    result.get("elapsed_sec", "?"),
                    "-", "-", "-", "오류"
                ])
            else:
                verify = result.get("verify", {})
                cosine_before = result.get("metrics", {}).get("face_cosine_before", {})
                cosine_after = verify.get("cosine", {})
                overall_success = verify.get("overall_success", False)

                # 첫 번째 모델 기준으로 표시
                first_model = list(cosine_before.keys())[0] if cosine_before else "unknown"
                cos_before = cosine_before.get(first_model, "-")
                cos_after = cosine_after.get(first_model, "-")

                if overall_success:
                    final_result = "❌ 인식됨"
                else:
                    final_result = "✓ 미인식"

                writer.writerow([
                    result["filename"],
                    "성공",
                    result["elapsed_sec"],
                    f"{cos_before:.3f}" if isinstance(cos_before, float) else cos_before,
                    f"{cos_after:.3f}" if isinstance(cos_after, float) else cos_after,
                    "예" if overall_success else "아니오",
                    final_result
                ])
    print(f"✓ CSV: {csv_path}")

    # 통계
    print("\n" + "=" * 70)
    print("📈 통계")
    print("=" * 70)

    success_count = sum(1 for r in results if r["status"] == "success")
    failed_count = len(results) - success_count

    print(f"총 테스트: {len(results)}개")
    print(f"  ✓ 성공: {success_count}개")
    print(f"  ✗ 실패: {failed_count}개")

    # FaceNet 검증 통계
    protection_success = sum(
        1 for r in results
        if r["status"] == "success"
        and not r.get("verify", {}).get("overall_success", False)
    )

    print(f"\nFaceNet 얼굴인식 차단 성공: {protection_success}/{success_count} ✓")

    if protection_success == success_count:
        print("🎉 모든 사진에서 얼굴인식이 성공적으로 차단되었습니다!")
    elif protection_success == 0:
        print("⚠️  모든 사진에서 얼굴인식이 차단되지 않았습니다.")
    else:
        print(f"⚠️  일부 사진({protection_success}/{success_count})에서만 차단되었습니다.")

    print("\n✅ 테스트 완료!")
    print(f"결과 폴더: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
