#!/usr/bin/env python3
"""
Phase 8B: 색공간 변경 테스트
목표: RGB vs YUV vs HSV에서 공격 효과 비교
- Phase 8A에서 찾은 최적 epsilon 사용
- 색공간별 PSNR/SSIM 비교
- 모델 성공률 비교
"""

import requests
import json
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2
from PIL import Image
import base64
import io

# 설정
BACKEND_URL = "http://localhost:8000"
PROTECTED_DIR = Path("/Users/wook/Desktop/deepfake/보호사진")
ORIGINAL_IMAGE = PROTECTED_DIR / "original.jpg"
TEST_RESULTS_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
TEST_RESULTS_DIR.mkdir(exist_ok=True)

# 테스트할 색공간
COLOR_SPACES = {
    "RGB": "원본 (기준)",
    "YUV": "밝기-색상 분리 (저주파 강화 가능성)",
    "HSV": "색상-채도-명도 분리"
}

# Phase 6,7 저주파 공격 재현 + 색공간 비교
EPSILON_VALUES = [0.4]  # Phase 6,7과 동일
STEPS = 200  # Phase 6,7과 동일
LOSS_TYPE = "cosine"
ATTACK_TYPE = "pgd"  # 저주파 공격

print("=" * 100)
print("🌈 Phase 8B: 색공간 변경 테스트")
print("=" * 100)
print(f"\n📊 테스트 설정:")
print(f"   색공간: {list(COLOR_SPACES.keys())}")
print(f"   Epsilon: {EPSILON_VALUES}")
print(f"   Steps: {STEPS}")

def convert_colorspace(image_path, colorspace):
    """이미지를 특정 색공간으로 변환"""
    # 원본 이미지 로드
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    if colorspace == "RGB":
        # BGR -> RGB
        img_converted = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif colorspace == "YUV":
        # BGR -> YUV
        img_converted = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    elif colorspace == "HSV":
        # BGR -> HSV
        img_converted = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    else:
        return None
    
    return img_converted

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

def protect_image(image_path, epsilon, steps):
    """이미지 보호 처리"""
    try:
        with open(image_path, "rb") as f:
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
    print("\n❌ 백엔드가 켜져있지 않습니다.")
    exit(1)

if not ORIGINAL_IMAGE.exists():
    print(f"\n❌ 원본 이미지를 찾을 수 없습니다: {ORIGINAL_IMAGE}")
    exit(1)

# ============ 메인 테스트 루프 ============
print(f"\n{'='*100}")
print("🧪 색공간 변경 테스트 시작")
print(f"{'='*100}\n")

all_results = {
    "timestamp": datetime.now().strftime('%Y%m%d_%H%M%S'),
    "config": {
        "color_spaces": list(COLOR_SPACES.keys()),
        "epsilon_values": EPSILON_VALUES,
        "steps": STEPS,
    },
    "results": {}
}

for colorspace in COLOR_SPACES.keys():
    print(f"\n{'='*100}")
    print(f"🌈 색공간: {colorspace} ({COLOR_SPACES[colorspace]})")
    print(f"{'='*100}\n")
    
    # 색공간별 임시 이미지 생성
    if colorspace != "RGB":
        print(f"⏳ {colorspace} 색공간 변환 중...", end=" ", flush=True)
        img_converted = convert_colorspace(ORIGINAL_IMAGE, colorspace)
        if img_converted is None:
            print("✗ 실패")
            continue
        
        # 임시 저장
        temp_input = PROTECTED_DIR / f"temp_input_{colorspace}.png"
        cv2.imwrite(str(temp_input), img_converted)
        print("✓")
        test_input = temp_input
    else:
        test_input = ORIGINAL_IMAGE
    
    all_results["results"][colorspace] = {}
    
    for epsilon in EPSILON_VALUES:
        print(f"\n  📌 Epsilon = {epsilon}")
        
        # 1. 보호 처리
        print(f"    ⏳ 보호 처리 중...", end=" ", flush=True)
        t0 = time.time()
        protect_result, error = protect_image(test_input, epsilon, STEPS)
        elapsed = time.time() - t0
        
        if error:
            print(f"✗ 실패: {error}")
            all_results["results"][colorspace][epsilon] = {
                "status": "error",
                "error": error
            }
            continue
        
        print(f"✓ ({elapsed:.1f}초)")
        
        metrics = protect_result.get("metrics", {})
        protected_b64 = protect_result.get("protected_image_base64", "")
        
        # 2. 이미지 임시 저장
        temp_protected = PROTECTED_DIR / f"temp_protected_{colorspace}_{epsilon}.png"
        try:
            image_data = base64.b64decode(protected_b64)
            image = Image.open(io.BytesIO(image_data))
            image.save(temp_protected)
        except Exception as e:
            print(f"    ⚠️  이미지 저장 실패: {e}")
            continue
        
        # 3. 모델별 검증 (RGB로 변환 후 검증)
        print(f"    🔍 모델 검증 중...", end=" ", flush=True)
        verify_result, error = verify_images(ORIGINAL_IMAGE, temp_protected)
        print(f"✓")
        
        if error:
            print(f"    ⚠️  검증 실패: {error}")
            all_results["results"][colorspace][epsilon] = {
                "status": "verify_error",
                "error": error,
                "metrics": metrics
            }
            temp_protected.unlink()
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
        psnr = f"{metrics.get('psnr'):.2f}" if isinstance(metrics.get('psnr'), (int, float)) else "?"
        ssim = f"{metrics.get('ssim'):.4f}" if isinstance(metrics.get('ssim'), (int, float)) else "?"
        print(f"\n      📊 PSNR: {psnr} dB")
        print(f"      📊 SSIM: {ssim}")
        
        facenet_success = sum(1 for v in success_per_model.values() if v)
        vgg_success = not deepface.get("vgg_face", {}).get('verified', True)
        arc_success = not deepface.get("arcface", {}).get('verified', True)
        
        print(f"      🔹 FaceNet: {facenet_success}/3 성공")
        print(f"      🔹 VGG-Face: {'✓' if vgg_success else '❌'}")
        print(f"      🔹 ArcFace: {'✓' if arc_success else '❌'}")
        
        all_results["results"][colorspace][epsilon] = result_data
        temp_protected.unlink()
    
    # 색공간 임시 파일 정리
    if colorspace != "RGB" and temp_input.exists():
        temp_input.unlink()

# ============ 결과 정리 및 저장 ============
print(f"\n{'='*100}")
print("📊 색공간별 최적 Epsilon 비교")
print(f"{'='*100}\n")

print(f"{'색공간':<15} {'최적 Epsilon':<15} {'VGG-Face 성공':<15} {'FaceNet 성공':<15}")
print("-" * 100)

for colorspace in COLOR_SPACES.keys():
    if colorspace not in all_results["results"]:
        continue
    
    cs_results = all_results["results"][colorspace]
    
    # VGG-Face 성공한 epsilon 찾기
    vgg_success_eps = []
    facenet_success_eps = []
    
    for eps, data in cs_results.items():
        if data.get("status") == "success":
            deepface = data.get("deepface", {})
            vgg = deepface.get("vgg_face", {})
            if not vgg.get('verified', True):
                vgg_success_eps.append(eps)
            
            facenet = data.get("facenet", {})
            if sum(1 for v in facenet.get("success_per_model", {}).values() if v) > 0:
                facenet_success_eps.append(eps)
    
    vgg_str = f"ε={vgg_success_eps[0]}" if vgg_success_eps else "X"
    facenet_str = f"ε={facenet_success_eps[0]}" if facenet_success_eps else "X"
    
    print(f"{colorspace:<15} {vgg_str:<15} {vgg_str:<15} {facenet_str:<15}")

# 저장
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = TEST_RESULTS_DIR / f"phase8b_colorspace_{timestamp}.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print(f"\n✓ 결과 저장: {output_path}")

print(f"\n{'='*100}")
print("✓ Phase 8B 색공간 테스트 완료!")
print(f"{'='*100}")

