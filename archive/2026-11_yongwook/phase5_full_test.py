#!/usr/bin/env python3
"""
Phase 5 완전 테스트: PGD 공격 (모멘텀 추가)
epsilon=0.40, steps=200, 모멘텀=0.9

목표: 더 정교한 최적화로 ArcFace 공략
예상 성공률: 30-40% (vs Phase 4의 0%)
"""

import json
import csv
from pathlib import Path
from datetime import datetime
import requests
import shutil
import base64
import io
from PIL import Image

# 설정
BACKEND_URL = "http://localhost:8000"
PROTECTED_DIR = Path("/Users/wook/Desktop/deepfake/보호사진")
ORIGINAL_IMAGE = PROTECTED_DIR / "original.jpg"
OUTPUT_DIR = PROTECTED_DIR / "05"
TEST_RESULTS_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
TEST_RESULTS_DIR.mkdir(exist_ok=True)

# Phase 5 파라미터 (PGD)
EPSILON = 0.40
STEPS = 200
LOSS_TYPE = "cosine"
TARGET_COSINE = -1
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

def protect_image(image_path, epsilon, steps, loss_type, target_cosine):
    """이미지 보호 처리 (PGD)"""
    try:
        with open(image_path, "rb") as f:
            files = {"file": f}
            data = {
                "epsilon": epsilon,
                "steps": steps,
                "use_photoguard": False,
                "target_cosine": target_cosine,
                "loss_type": loss_type,
                "use_lpips": False,
                "use_smoothing": False,
                "snapshot_steps": ""
            }

            resp = requests.post(
                f"{BACKEND_URL}/protect",
                files=files,
                data=data,
                timeout=900
            )

        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"

        return resp.json(), None
    except Exception as e:
        return None, str(e)

def verify_images(original_path, candidate_path, threshold=0.5):
    """두 이미지 비교: FaceNet + DeepFace"""
    try:
        with open(original_path, "rb") as f1, open(candidate_path, "rb") as f2:
            files = {
                "original_file": f1,
                "candidate_file": f2
            }
            data = {
                "threshold": threshold,
                "include_deepface": True
            }

            resp = requests.post(
                f"{BACKEND_URL}/verify",
                files=files,
                data=data,
                timeout=120
            )

        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"

        return resp.json(), None
    except Exception as e:
        return None, str(e)

def save_image_from_base64(base64_str, output_path):
    """Base64 이미지 저장"""
    try:
        image_data = base64.b64decode(base64_str)
        image = Image.open(io.BytesIO(image_data))
        image.save(output_path)
        return True
    except Exception as e:
        print(f"  ✗ 이미지 저장 실패: {e}")
        return False

def main():
    print("=" * 100)
    print("🚀 Phase 5: PGD 공격 (모멘텀 + 증가 step_size) - 완전 테스트")
    print("=" * 100)

    if not check_backend():
        print("\n❌ 백엔드 서버가 꺼져있습니다.")
        return

    if not ORIGINAL_IMAGE.exists():
        print(f"\n❌ 원본 이미지를 찾을 수 없습니다: {ORIGINAL_IMAGE}")
        return

    print(f"\n📸 원본 이미지: {ORIGINAL_IMAGE.name}")
    print(f"⚙️  Phase 5 설정 (PGD 공격):")
    print(f"   - epsilon: {EPSILON}")
    print(f"   - steps: {STEPS}")
    print(f"   - step_size: epsilon/6 (Phase 4의 epsilon/12에서 2배 증가)")
    print(f"   - 모멘텀: 0.9 (더 정교한 최적화)")
    print(f"   - loss_type: {LOSS_TYPE}")
    print(f"   - 예상 시간: 60-90초")

    # 05 폴더 정리
    if OUTPUT_DIR.exists():
        print(f"\n🗑️  기존 05 폴더 정리 중...")
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"✓ 05 폴더 생성 완료: {OUTPUT_DIR}")

    # ===== STEP 1: 원본 이미지 보호 처리 =====
    print(f"\n" + "=" * 100)
    print("📝 STEP 1: 원본 이미지 보호 처리 중 (PGD)... (약 60-90초 소요)")
    print("=" * 100)

    import time
    t0 = time.time()
    protect_result, error = protect_image(ORIGINAL_IMAGE, EPSILON, STEPS, LOSS_TYPE, TARGET_COSINE)
    elapsed = time.time() - t0

    if error:
        print(f"✗ 보호 처리 실패: {error}")
        return

    print(f"✓ 보호 처리 완료! (소요시간: {elapsed:.1f}초)")

    metrics = protect_result.get("metrics", {})
    print(f"\n📊 보호 메트릭:")

    cosine_before = metrics.get('face_cosine_before', {})
    cosine_after = metrics.get('face_cosine_after', {})

    if isinstance(cosine_before, dict):
        for model, val in cosine_before.items():
            after_val = cosine_after.get(model, "?")
            after_str = f"{after_val:.4f}" if isinstance(after_val, (int, float)) else str(after_val)
            print(f"   - {model}: {val:.4f} → {after_str}")

    psnr = metrics.get('psnr', '?')
    ssim = metrics.get('ssim', '?')
    psnr_str = f"{psnr:.2f}" if isinstance(psnr, (int, float)) else str(psnr)
    ssim_str = f"{ssim:.4f}" if isinstance(ssim, (int, float)) else str(ssim)

    print(f"   - PSNR: {psnr_str}")
    print(f"   - SSIM: {ssim_str}")

    # 최종 보호된 사진 저장
    protected_image_base64 = protect_result.get("protected_image_base64", "")
    protected_image_path = OUTPUT_DIR / "protected_final.png"

    if save_image_from_base64(protected_image_base64, protected_image_path):
        print(f"✓ 최종 보호 사진 저장: {protected_image_path.name}")
    else:
        print(f"✗ 최종 보호 사진 저장 실패")
        return

    # ===== STEP 2: 저장된 모든 사진 테스트 =====
    print(f"\n" + "=" * 100)
    print("🧪 STEP 2: 보호된 이미지 테스트 중...")
    print("=" * 100)

    protected_files = sorted([
        f for f in OUTPUT_DIR.iterdir()
        if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
    ])

    if not protected_files:
        print(f"❌ 보호된 이미지를 찾을 수 없습니다")
        return

    print(f"\n📁 테스트할 이미지: {len(protected_files)}개")

    test_results = []
    arcface_success_count = 0

    print(f"\n" + "-" * 100)

    for i, protected_path in enumerate(protected_files, 1):
        print(f"\n[{i}/{len(protected_files)}] {protected_path.name}")
        print(f"  → 검증 중...", end=" ", flush=True)

        verify_result, error = verify_images(ORIGINAL_IMAGE, protected_path, THRESHOLD)

        if error:
            print(f"✗ 오류: {error}")
            result = {
                "filename": protected_path.name,
                "status": "error",
                "error": error
            }
        else:
            print(f"✓")

            cosine = verify_result.get("cosine", {})
            success_per_model = verify_result.get("success_per_model", {})
            facenet_success = verify_result.get("success", False)

            deepface = verify_result.get("deepface", {})
            deepface_vgg = deepface.get("VGG-Face", {})
            deepface_arcface = deepface.get("ArcFace", {})

            arcface_verified = deepface_arcface.get("verified", False)
            arcface_distance = deepface_arcface.get("distance", "?")

            print(f"    📊 FaceNet:")
            for model, cosine_val in cosine.items():
                is_success = success_per_model.get(model, False)
                status = "✓ 미인식" if is_success else "❌ 인식됨"
                print(f"       {model}: {cosine_val:.4f} {status}")

            print(f"    🔍 DeepFace:")

            vgg_dist = deepface_vgg.get('distance', '?')
            vgg_dist_str = f"{vgg_dist:.4f}" if isinstance(vgg_dist, (int, float)) else str(vgg_dist)
            vgg_status = '✓ 미인식' if not deepface_vgg.get('verified', True) else '❌ 인식됨'
            print(f"       VGG-Face:  {vgg_dist_str} {vgg_status}")

            arcface_dist_str = f"{arcface_distance:.4f}" if isinstance(arcface_distance, (int, float)) else str(arcface_distance)
            arcface_status = '✓ 미인식' if not arcface_verified else '❌ 인식됨'
            print(f"       ArcFace:   {arcface_dist_str} {arcface_status}")

            if not arcface_verified:
                arcface_success_count += 1
                print(f"    🎉🎉🎉 ArcFace 성공!!!")

            result = {
                "filename": protected_path.name,
                "status": "success",
                "facenet": {
                    "cosine": cosine,
                    "success_per_model": success_per_model
                },
                "deepface": {
                    "vgg_face": deepface_vgg,
                    "arcface": deepface_arcface
                }
            }

        test_results.append(result)

    # ===== STEP 3: 결과 저장 =====
    print(f"\n" + "=" * 100)
    print("📊 결과 저장 및 분석")
    print("=" * 100)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    json_path = TEST_RESULTS_DIR / f"phase5_result_{timestamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "phase": "Phase 5 (PGD 공격)",
            "epsilon": EPSILON,
            "steps": STEPS,
            "loss_type": LOSS_TYPE,
            "step_size": "epsilon/6 (2x increase from Phase 4)",
            "momentum": 0.9,
            "strategy": "Projected Gradient Descent with Momentum",
            "total_tests": len(protected_files),
            "arcface_success_count": arcface_success_count,
            "arcface_success_rate": f"{(arcface_success_count / len(protected_files) * 100):.1f}%",
            "results": test_results,
            "timestamp": timestamp
        }, f, indent=2, ensure_ascii=False)
    print(f"✓ JSON: {json_path}")

    # ===== 최종 통계 =====
    print(f"\n" + "=" * 100)
    print("📈 최종 결과")
    print("=" * 100)

    total = len([r for r in test_results if r["status"] == "success"])

    print(f"\n총 테스트: {total}개")
    print(f"\n🔹 DeepFace-ArcFace 보호 성공: {arcface_success_count}/{total} ({arcface_success_count/total*100:.1f}%) ⭐")

    print(f"\n" + "=" * 100)
    if arcface_success_count > 0:
        success_rate = (arcface_success_count / total * 100)
        print(f"🎉🎉🎉 ArcFace {arcface_success_count}개 사진 성공! ({success_rate:.0f}%) Phase 5 성공!! 🎉🎉🎉")
    else:
        print(f"⚠️  Phase 5 실패 (0% 성공률)")
        print(f"    → 다음: Phase 6 (C&W 공격) 또는 화이트박스 공격 시도")

    print(f"\n📁 저장 위치: {TEST_RESULTS_DIR}")
    print(f"📁 보호 사진 폴더: {OUTPUT_DIR}")
    print("=" * 100)

if __name__ == "__main__":
    main()
