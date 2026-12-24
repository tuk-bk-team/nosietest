#!/usr/bin/env python3
"""
Phase 8D: 파라미터 미세조정
목표: VGG-Face까지 우회하는 epsilon/steps 조합 찾기
- RGB 색공간 (깔끔함 유지)
- PGD 저주파 공격
- epsilon & steps 변화
"""

import requests
import json
import time
from pathlib import Path
from datetime import datetime
import base64
import io
from PIL import Image

# 설정
BACKEND_URL = "http://localhost:8000"
PROTECTED_DIR = Path("/Users/wook/Desktop/deepfake/보호사진")
ORIGINAL_IMAGE = PROTECTED_DIR / "original.jpg"
TEST_RESULTS_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
TEST_RESULTS_DIR.mkdir(exist_ok=True)

# 테스트 파라미터 (VGG-Face를 목표로)
CONFIGS = [
    # (epsilon, steps, description)
    (0.35, 250, "낮은 ε, 높은 steps"),
    (0.4, 250, "기본 ε, 높은 steps"),
    (0.45, 250, "중간 ε, 높은 steps"),
    (0.5, 250, "높은 ε, 높은 steps"),
    (0.4, 300, "기본 ε, 매우 높은 steps"),
    (0.45, 300, "중간 ε, 매우 높은 steps"),
]

LOSS_TYPE = "cosine"
ATTACK_TYPE = "pgd"

print("=" * 110)
print("🎯 Phase 8D: 파라미터 미세조정 (VGG-Face 우회 목표)")
print("=" * 110)
print(f"\n📊 테스트 설정:")
print(f"   Attack: {ATTACK_TYPE.upper()} (저주파)")
print(f"   Epsilon: {[c[0] for c in CONFIGS]}")
print(f"   Steps: {sorted(set([c[1] for c in CONFIGS]))}")
print(f"   Loss Type: {LOSS_TYPE}\n")

def check_backend():
    """백엔드 서버 연결 확인"""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if resp.status_code == 200:
            print(f"✓ 백엔드 연결 성공\n")
            return True
    except Exception as e:
        print(f"✗ 백엔드 연결 실패: {e}\n")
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

if not check_backend():
    print("❌ 백엔드가 켜져있지 않습니다.")
    exit(1)

if not ORIGINAL_IMAGE.exists():
    print(f"❌ 원본 이미지를 찾을 수 없습니다: {ORIGINAL_IMAGE}")
    exit(1)

# ============ 메인 테스트 루프 ============
print(f"{'='*110}")
print("🧪 파라미터 미세조정 테스트 시작")
print(f"{'='*110}\n")

all_results = {
    "timestamp": datetime.now().strftime('%Y%m%d_%H%M%S'),
    "config": {
        "attack_type": ATTACK_TYPE,
        "loss_type": LOSS_TYPE,
        "color_space": "RGB"
    },
    "results": {}
}

best_config = None
best_score = -1

for i, (epsilon, steps, desc) in enumerate(CONFIGS, 1):
    config_key = f"eps{epsilon}_steps{steps}"
    
    print(f"[{i}/{len(CONFIGS)}] Epsilon={epsilon}, Steps={steps} ({desc})")
    
    # 1. 보호 처리
    print(f"  ⏳ 보호 처리 중...", end=" ", flush=True)
    t0 = time.time()
    protect_result, error = protect_image(epsilon, steps)
    elapsed = time.time() - t0
    
    if error:
        print(f"✗ 실패: {error}")
        all_results["results"][config_key] = {
            "status": "error",
            "error": error
        }
        continue
    
    print(f"✓ ({elapsed:.1f}초)")
    
    metrics = protect_result.get("metrics", {})
    protected_b64 = protect_result.get("protected_image_base64", "")
    
    # 2. 이미지 임시 저장
    temp_path = PROTECTED_DIR / f"temp_eps{epsilon}_steps{steps}.png"
    try:
        image_data = base64.b64decode(protected_b64)
        image = Image.open(io.BytesIO(image_data))
        image.save(temp_path)
    except Exception as e:
        print(f"  ⚠️  이미지 저장 실패: {e}")
        continue
    
    # 3. 모델별 검증
    print(f"  🔍 모델 검증 중...", end=" ", flush=True)
    verify_result, error = verify_images(ORIGINAL_IMAGE, temp_path)
    print(f"✓")
    
    if error:
        print(f"  ⚠️  검증 실패: {error}")
        all_results["results"][config_key] = {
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
    psnr = f"{metrics.get('psnr', 0):.2f}" if isinstance(metrics.get('psnr'), (int, float)) else "?"
    ssim = f"{metrics.get('ssim', 0):.4f}" if isinstance(metrics.get('ssim'), (int, float)) else "?"
    
    facenet_success = sum(1 for v in success_per_model.values() if v)
    vgg_success = not deepface.get("vgg_face", {}).get('verified', True)
    arc_success = not deepface.get("arcface", {}).get('verified', True)
    
    print(f"  📊 PSNR: {psnr} dB | SSIM: {ssim}")
    print(f"  🔹 FaceNet: {facenet_success}/3 | VGG: {'✅' if vgg_success else '❌'} | Arc: {'✅' if arc_success else '❌'}")
    
    # 점수 계산 (VGG-Face 우회 + FaceNet 유지 + PSNR 높음)
    score = 0
    if vgg_success:
        score += 100  # VGG-Face 우회
    if facenet_success > 0:
        score += 50   # FaceNet 유지
    if psnr != "?":
        psnr_val = float(psnr)
        score += (psnr_val / 50) * 30  # PSNR 높을수록 좋음 (normalize)
    
    print(f"  🎯 점수: {score:.1f}")
    
    if score > best_score:
        best_score = score
        best_config = (epsilon, steps, config_key)
    
    all_results["results"][config_key] = result_data
    temp_path.unlink()
    print()

# ============ 결과 정리 및 저장 ============
print(f"\n{'='*110}")
print("📊 최종 결과")
print(f"{'='*110}\n")

print(f"{'Config':<20} {'PSNR':<10} {'FaceNet':<12} {'VGG-Face':<12} {'점수':<10}")
print("-" * 110)

for config_key, result in all_results["results"].items():
    if result.get("status") == "success":
        metrics = result.get("metrics", {})
        psnr = f"{metrics.get('psnr', 0):.2f}" if metrics.get('psnr') else "?"
        facenet = sum(1 for v in result.get('facenet', {}).get('success_per_model', {}).values() if v)
        vgg = "✅" if not result.get('deepface', {}).get('vgg_face', {}).get('verified', True) else "❌"
        
        # 재계산
        score = 0
        if not result.get('deepface', {}).get('vgg_face', {}).get('verified', True):
            score += 100
        if facenet > 0:
            score += 50
        if psnr != "?":
            score += (float(psnr) / 50) * 30
        
        print(f"{config_key:<20} {psnr:<10} {facenet}/3{'':<8} {vgg:<12} {score:.1f}")

if best_config:
    print(f"\n🏆 최고 성능: {best_config[0]} epsilon, {best_config[1]} steps")
    print(f"   점수: {best_score:.1f}")

# 저장
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = TEST_RESULTS_DIR / f"phase8d_tuning_{timestamp}.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print(f"\n✓ 결과 저장: {output_path}")
print(f"\n{'='*110}")
print("✓ Phase 8D 파라미터 미세조정 완료!")
print(f"{'='*110}")

