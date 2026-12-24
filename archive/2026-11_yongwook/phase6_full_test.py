#!/usr/bin/env python3
"""
Phase 6 완전 테스트: C&W 공격 (Carlini-Wagner)
epsilon=0.40, steps=200, c_constant=100, lr=0.01

목표: 더 강력한 최적화로 ArcFace 공략
예상 성공률: 40-60% (vs Phase 5의 0%)

C&W 공격의 장점:
- gradient를 직접 사용 (부호 기반이 아님)
- L2 정규화로 perturbation 크기 제어
- 더 섬세한 최적화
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
OUTPUT_DIR = PROTECTED_DIR / "06"
TEST_RESULTS_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
TEST_RESULTS_DIR.mkdir(exist_ok=True)

# Phase 6 파라미터 (C&W - 초강력 버전)
EPSILON = 0.60  # 훨씬 더 큼 (PNG 손실을 견디기 위해)
STEPS = 300  # 더 많은 스텝
LOSS_TYPE = "cosine"  # cosine이 더 안정적
TARGET_COSINE = -1
THRESHOLD = 0.5

# C&W 파라미터 (극한 공격)
C_CONSTANT = 5.0  # 극도로 작음: perturbation 크기 극대화
LR_CW = 0.1  # 매우 큰 학습률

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

def protect_image(image_path, epsilon, steps, loss_type, target_cosine, c_constant, lr_cw):
    """이미지 보호 처리 (C&W)"""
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
                "snapshot_steps": "",
                "attack_type": "cw",
                "c_constant": c_constant,
                "lr_cw": lr_cw,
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
    print("🚀 Phase 6: C&W 공격 (Carlini-Wagner) - 완전 테스트")
    print("=" * 100)

    if not check_backend():
        print("\n❌ 백엔드 서버가 꺼져있습니다.")
        return

    if not ORIGINAL_IMAGE.exists():
        print(f"\n❌ 원본 이미지를 찾을 수 없습니다: {ORIGINAL_IMAGE}")
        return

    print(f"\n📸 원본 이미지: {ORIGINAL_IMAGE.name}")
    print(f"⚙️  Phase 6 설정 (C&W 공격):")
    print(f"   - epsilon: {EPSILON}")
    print(f"   - steps: {STEPS}")
    print(f"   - c_constant: {C_CONSTANT} (perturbation vs attack 트레이드오프)")
    print(f"   - lr: {LR_CW} (학습률)")
    print(f"   - loss_type: {LOSS_TYPE}")
    print(f"   - 예상 시간: 60-90초")

    # 06 폴더 정리
    if OUTPUT_DIR.exists():
        print(f"\n🗑️  기존 06 폴더 정리 중...")
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"✓ 06 폴더 생성 완료: {OUTPUT_DIR}")

    # ===== STEP 1: 원본 이미지 보호 처리 =====
    print(f"\n" + "=" * 100)
    print("📝 STEP 1: 원본 이미지 보호 처리 중 (C&W)... (약 60-90초 소요)")
    print("=" * 100)

    import time
    t0 = time.time()
    protect_result, error = protect_image(ORIGINAL_IMAGE, EPSILON, STEPS, LOSS_TYPE, TARGET_COSINE, C_CONSTANT, LR_CW)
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

    # 최종 보호된 사진 저장 (BMP로 저장 - PNG 손실 없음)
    protected_image_base64 = protect_result.get("protected_image_base64", "")
    protected_image_path_bmp = OUTPUT_DIR / "protected_final.bmp"
    protected_image_path_png = OUTPUT_DIR / "protected_final.png"

    if save_image_from_base64(protected_image_base64, protected_image_path_bmp):
        print(f"✓ 최종 보호 사진 저장 (BMP): {protected_image_path_bmp.name}")
        # 호환성을 위해 PNG도 저장
        img_bmp = Image.open(protected_image_path_bmp)
        img_bmp.save(protected_image_path_png, "PNG", quality=95)
        protected_image_path = protected_image_path_bmp
    else:
        print(f"✗ 최종 보호 사진 저장 실패")
        return

    # ===== STEP 2: 저장된 모든 사진 테스트 =====
    print(f"\n" + "=" * 100)
    print("🧪 STEP 2: 보호된 이미지 테스트 중...")
    print("=" * 100)

    protected_files = sorted([
        f for f in OUTPUT_DIR.iterdir()
        if f.suffix.lower() in ['.bmp', '.png', '.jpg', '.jpeg']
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

    json_path = TEST_RESULTS_DIR / f"phase6_result_{timestamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "phase": "Phase 6 (C&W 공격)",
            "epsilon": EPSILON,
            "steps": STEPS,
            "loss_type": LOSS_TYPE,
            "c_constant": C_CONSTANT,
            "lr": LR_CW,
            "strategy": "Carlini-Wagner (L2-FGSM variant)",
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
        print(f"🎉🎉🎉 ArcFace {arcface_success_count}개 사진 성공! ({success_rate:.0f}%) Phase 6 성공!! 🎉🎉🎉")
    else:
        print(f"⚠️  Phase 6 실패 (0% 성공률)")
        print(f"    → c_constant 조정 시도 또는 Phase 7 (공격 파라미터 조정)")

    print(f"\n📁 저장 위치: {TEST_RESULTS_DIR}")
    print(f"📁 보호 사진 폴더: {OUTPUT_DIR}")
    print("=" * 100)

if __name__ == "__main__":
    main()
