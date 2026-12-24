#!/usr/bin/env python3
"""
Phase 6,7 정확한 설정으로 재현
파일 이름 = 변경한 파라미터만 표시
"""

import requests
import json
import base64
import io
import time
from pathlib import Path
from PIL import Image

BACKEND_URL = "http://localhost:8000"
PROTECTED_DIR = Path("/Users/wook/Desktop/deepfake/보호사진")
ORIGINAL_IMAGE = PROTECTED_DIR / "original.jpg"
OUTPUT_DIR = PROTECTED_DIR / "11_exact_phase6_7"
OUTPUT_DIR.mkdir(exist_ok=True)

# Phase 6,7 정확한 설정 기반 미세 조정
CONFIGS = [
    # (epsilon, steps, c_constant, lr_cw, attack_type, description)
    (0.4, 200, 100.0, 0.01, "c&w", "Phase 6 원본"),
    (0.35, 200, 100.0, 0.01, "c&w", "epsilon ↓"),
    (0.45, 200, 100.0, 0.01, "c&w", "epsilon ↑"),
    (0.4, 150, 100.0, 0.01, "c&w", "steps ↓"),
    (0.4, 250, 100.0, 0.01, "c&w", "steps ↑"),
]

LOSS_TYPE = "cosine"

print("=" * 130)
print("🎨 Phase 정확 검증: Phase 6 설정으로 재현")
print("=" * 130)
print(f"\n📊 Phase 6 기본 설정:")
print(f"   Attack: C&W")
print(f"   Epsilon: 0.4, Steps: 200")
print(f"   C_constant: 100.0, LR: 0.01")
print(f"\n변경사항별 테스트:\n")

def protect_image(epsilon, steps, c_constant, lr_cw, attack_type):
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
                "attack_type": attack_type,
                "c_constant": c_constant,
                "lr_cw": lr_cw,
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

results = []

for i, (epsilon, steps, c_const, lr, attack, desc) in enumerate(CONFIGS, 1):
    # 파일명: 변경사항만 표시
    if epsilon != 0.4:
        filename = f"eps_{epsilon:.2f}_{desc}.png"
    elif steps != 200:
        filename = f"steps_{steps}_{desc}.png"
    else:
        filename = f"PHASE6_ORIGINAL_{desc}.png"
    
    print(f"[{i}/{len(CONFIGS)}] {filename}")
    print(f"        {desc} (eps={epsilon}, steps={steps}, C={c_const}, lr={lr})", end=" ", flush=True)
    
    # 보호 처리
    t0 = time.time()
    protect_result, error = protect_image(epsilon, steps, c_const, lr, attack)
    elapsed = time.time() - t0
    
    if error:
        print(f"✗ 실패: {error}")
        continue
    
    # 이미지 저장
    metrics = protect_result.get("metrics", {})
    protected_b64 = protect_result.get("protected_image_base64", "")
    
    try:
        image_data = base64.b64decode(protected_b64)
        image = Image.open(io.BytesIO(image_data))
        
        output_path = OUTPUT_DIR / filename
        image.save(output_path)
        
        psnr = metrics.get('psnr', 0)
        ssim = metrics.get('ssim', 0)
        
        print(f"✓ PSNR {psnr:.2f} dB ({elapsed:.0f}s)")
        
        results.append({
            "filename": filename,
            "psnr": psnr,
            "ssim": ssim,
            "description": desc
        })
        
    except Exception as e:
        print(f"✗ 저장 실패: {e}")

print()
print("=" * 130)
print("📊 결과 비교\n")

print(f"{'파일명':<50} {'PSNR':<10} {'설명':<30}")
print("-" * 130)

for result in results:
    psnr = result['psnr']
    print(f"{result['filename']:<50} {psnr:.2f}{'':<6} {result['description']:<30}")

print()
print("=" * 130)
print(f"✅ Phase 6 정확 설정으로 생성 완료!")
print(f"📁 {OUTPUT_DIR.name}/")
print(f"\n🔍 비교하실 때: PHASE6_ORIGINAL_*.png 를 먼저 보시고")
print(f"   다른 파일들과 노이즈/품질 비교하세요!")

import subprocess
subprocess.run(['open', str(OUTPUT_DIR)])

