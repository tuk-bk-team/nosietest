#!/usr/bin/env python3
"""
Phase 8: 저주파 Epsilon 스윕 테스트
목표: epsilon 0.5~1.2 범위에서 최적값 찾기
- 모든 모델 동시 테스트 (FaceNet, VGG-Face, ArcFace)
- PSNR/SSIM 메트릭
- 결과 시각화
"""

import requests
import json
import time
from pathlib import Path
from datetime import datetime
import numpy as np

# 설정
BACKEND_URL = "http://localhost:8000"
PROTECTED_DIR = Path("/Users/wook/Desktop/deepfake/보호사진")
ORIGINAL_IMAGE = PROTECTED_DIR / "original.jpg"
TEST_RESULTS_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
TEST_RESULTS_DIR.mkdir(exist_ok=True)

# Epsilon 테스트 범위
EPSILON_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
STEPS = 300
LOSS_TYPE = "cosine"
ATTACK_TYPE = "c&w"

print("=" * 100)
print("🚀 Phase 8: 저주파 Epsilon 스윕 테스트")
print("=" * 100)
print(f"\n📊 테스트 설정:")
print(f"   Epsilon: {EPSILON_VALUES}")
print(f"   Steps: {STEPS}")
print(f"   Loss Type: {LOSS_TYPE}")
print(f"   Attack Type: {ATTACK_TYPE}")

def check_backend():
    """백엔드 서버 연결 확인"""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if resp.status_code == 200:
            print(f"\n✓ 백엔드 연결 성공")
            return True
    except Exception as e:
        print(f"\n✗ 백엔드 연결 실패: {e}")
        return False

def protect_image(epsilon, steps):
    """이미지 보호 처리"""
    try:
        with open(ORIGINAL_IMAGE, "rb") as f:
            files = {"file": f}
            data = {
                "epsilon": epsilon,
                "steps": steps,
                "use_photoguard": False,
                "loss_type": LOSS_TYPE,
                "use_lpips": False,
                "use_smoothing": False,
                "snapshot_steps": "",
                "attack_type": ATTACK_TYPE,
                "c_constant": 5.0,
                "lr_cw": 0.1,
            }

            resp = requests.post(
                f"{BACKEND_URL}/protect",
                files=files,
                data=data,
                timeout=300
            )

        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"

        return resp.json(), None
    except Exception as e:
        return None, str(e)

def verify_images(original_path, candidate_path):
    """보호된 이미지 검증"""
    try:
        with open(original_path, "rb") as f1, open(candidate_path, "rb") as f2:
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
                timeout=120
            )

        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"

        return resp.json(), None
    except Exception as e:
        return None, str(e)

def save_results(results, filename):
    """결과 저장"""
    output_path = TEST_RESULTS_DIR / filename
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"✓ 결과 저장: {output_path}")
    return output_path

if not check_backend():
    print("\n❌ 백엔드가 켜져있지 않습니다. 먼저 백엔드를 시작하세요.")
    exit(1)

if not ORIGINAL_IMAGE.exists():
    print(f"\n❌ 원본 이미지를 찾을 수 없습니다: {ORIGINAL_IMAGE}")
    exit(1)

# ============ 메인 테스트 루프 ============
print(f"\n{'='*100}")
print("🧪 Epsilon 스윕 테스트 시작")
print(f"{'='*100}\n")

all_results = {
    "timestamp": datetime.now().strftime('%Y%m%d_%H%M%S'),
    "config": {
        "epsilon_values": EPSILON_VALUES,
        "steps": STEPS,
        "loss_type": LOSS_TYPE,
        "attack_type": ATTACK_TYPE
    },
    "results": {}
}

for epsilon in EPSILON_VALUES:
    print(f"\n{'='*100}")
    print(f"📌 Epsilon = {epsilon}")
    print(f"{'='*100}")
    
    # 1. 보호 처리
    print(f"\n⏳ 보호 처리 중 (약 2-3분)...", end=" ", flush=True)
    t0 = time.time()
    protect_result, error = protect_image(epsilon, STEPS)
    elapsed = time.time() - t0
    
    if error:
        print(f"✗ 실패: {error}")
        all_results["results"][epsilon] = {
            "status": "error",
            "error": error
        }
        continue
    
    print(f"✓ 완료 ({elapsed:.1f}초)")
    
    metrics = protect_result.get("metrics", {})
    protected_b64 = protect_result.get("protected_image_base64", "")
    
    # 2. 이미지 임시 저장
    import base64
    from PIL import Image
    import io
    
    temp_path = PROTECTED_DIR / f"temp_eps{epsilon}.png"
    try:
        image_data = base64.b64decode(protected_b64)
        image = Image.open(io.BytesIO(image_data))
        image.save(temp_path)
    except Exception as e:
        print(f"⚠️  이미지 저장 실패: {e}")
        continue
    
    # 3. 모델별 검증
    print(f"🔍 모델 검증 중...", end=" ", flush=True)
    verify_result, error = verify_images(ORIGINAL_IMAGE, temp_path)
    print(f"✓")
    
    if error:
        print(f"  ⚠️  검증 실패: {error}")
        all_results["results"][epsilon] = {
            "status": "verify_error",
            "error": error,
            "metrics": metrics
        }
        temp_path.unlink()
        continue
    
    # 4. 결과 정리
    cosine = verify_result.get("cosine", {})
    success_per_model = verify_result.get("success_per_model", {})
    deepface = verify_result.get("deepface", {})
    
    result_data = {
        "status": "success",
        "metrics": {
            "psnr": metrics.get('psnr'),
            "ssim": metrics.get('ssim'),
        },
        "facenet": {
            "cosine": cosine,
            "success_per_model": success_per_model
        },
        "deepface": deepface
    }
    
    # 5. 결과 출력
    print(f"\n  📊 메트릭:")
    psnr = metrics.get('psnr', '?')
    ssim = metrics.get('ssim', '?')
    psnr_str = f"{psnr:.2f}" if isinstance(psnr, (int, float)) else str(psnr)
    ssim_str = f"{ssim:.4f}" if isinstance(ssim, (int, float)) else str(ssim)
    print(f"     PSNR: {psnr_str} dB")
    print(f"     SSIM: {ssim_str}")
    
    print(f"\n  🔹 FaceNet:")
    for model, cos_val in cosine.items():
        is_success = success_per_model.get(model, False)
        status = "✓ 성공" if is_success else "❌ 실패"
        print(f"     {model}: {cos_val:.4f} {status}")
    
    print(f"\n  🔹 DeepFace:")
    vgg = deepface.get("vgg_face", {})
    vgg_dist = vgg.get("distance")
    vgg_status = "✓ 성공" if not vgg.get('verified', True) else "❌ 실패"
    if vgg_dist:
        print(f"     VGG-Face: {vgg_dist:.4f} {vgg_status}")
    
    arc = deepface.get("arcface", {})
    arc_dist = arc.get("distance")
    arc_status = "✓ 성공" if not arc.get('verified', True) else "❌ 실패"
    if arc_dist:
        print(f"     ArcFace: {arc_dist:.4f} {arc_status}")
    
    all_results["results"][epsilon] = result_data
    
    # 정리
    temp_path.unlink()
    
    print(f"\n  ⏱️  소요 시간: {elapsed:.1f}초")

# ============ 결과 정리 및 저장 ============
print(f"\n{'='*100}")
print("📊 결과 정리")
print(f"{'='*100}\n")

# 최적 epsilon 찾기
print("🎯 모델별 최적 Epsilon:")
print("-" * 100)

# FaceNet 성공률
facenet_success = {}
for eps, data in all_results["results"].items():
    if data.get("status") == "success":
        facenet = data.get("facenet", {})
        success_count = sum(1 for v in facenet.get("success_per_model", {}).values() if v)
        facenet_success[eps] = success_count

if facenet_success:
    best_facenet_eps = max(facenet_success, key=facenet_success.get)
    print(f"  FaceNet: epsilon={best_facenet_eps} ({facenet_success[best_facenet_eps]} 모델 성공)")

# VGG-Face 성공률
vgg_success = {}
for eps, data in all_results["results"].items():
    if data.get("status") == "success":
        deepface = data.get("deepface", {})
        vgg = deepface.get("vgg_face", {})
        if not vgg.get('verified', True):
            vgg_success[eps] = True

if vgg_success:
    print(f"  VGG-Face: epsilon={list(vgg_success.keys())} (모두 성공)")

# 저장
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
save_results(all_results, f"phase8_epsilon_sweep_{timestamp}.json")

# 간단한 통계
print(f"\n📈 통계:")
success_count = sum(1 for data in all_results["results"].values() if data.get("status") == "success")
total_count = len(all_results["results"])
print(f"  총 테스트: {total_count} (성공: {success_count})")

print(f"\n{'='*100}")
print("✓ Phase 8 Epsilon 스윕 테스트 완료!")
print(f"{'='*100}")

