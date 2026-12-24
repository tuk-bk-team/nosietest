#!/usr/bin/env python3
"""
06 폴더 정확한 기준으로 재현 및 미세 조정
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
OUTPUT_DIR = PROTECTED_DIR / "06_recreated"
OUTPUT_DIR.mkdir(exist_ok=True)

# 06 폴더 기준: epsilon 0.6, steps 300, c 5.0, lr 0.1
CONFIGS = [
    # (epsilon, steps, c_constant, lr_cw, description)
    (0.5, 300, 5.0, 0.1, "epsilon ↓ (0.5)"),
    (0.55, 300, 5.0, 0.1, "epsilon ↓ (0.55)"),
    (0.6, 300, 5.0, 0.1, "06 기준 정확"),
    (0.65, 300, 5.0, 0.1, "epsilon ↑ (0.65)"),
    (0.7, 300, 5.0, 0.1, "epsilon ↑ (0.7)"),
    (0.6, 250, 5.0, 0.1, "steps ↓ (250)"),
    (0.6, 350, 5.0, 0.1, "steps ↑ (350)"),
]

LOSS_TYPE = "cosine"
ATTACK_TYPE = "c&w"

print("=" * 130)
print("🎯 06 폴더 기준 정확 재현 (epsilon 0.6, steps 300, c 5.0, lr 0.1)")
print("=" * 130)
print(f"\n📊 기본 설정:\n   Attack: C&W\n   Epsilon: 0.6, Steps: 300\n   C_constant: 5.0, LR: 0.1\n")

def protect_image(epsilon, steps, c_constant, lr_cw):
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

print(f"{'='*130}")
print("🖼️  사진 생성 중\n")

results = []

for i, (epsilon, steps, c_const, lr, desc) in enumerate(CONFIGS, 1):
    if "정확" in desc:
        filename = f"EXACT_06_eps{epsilon}_steps{steps}.png"
    else:
        filename = f"eps{epsilon}_steps{steps}_{desc}.png"
    
    print(f"[{i:2d}/{len(CONFIGS)}] {filename:<50}", end=" ", flush=True)
    
    # 보호 처리
    t0 = time.time()
    protect_result, error = protect_image(epsilon, steps, c_const, lr)
    elapsed = time.time() - t0
    
    if error:
        print(f"✗ 실패")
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
            "epsilon": epsilon,
            "steps": steps,
            "psnr": psnr,
            "ssim": ssim,
            "description": desc
        })
        
    except Exception as e:
        print(f"✗ 저장 실패: {e}")

print(f"\n{'='*130}")
print("📊 생성 완료 요약\n")

print(f"{'파일명':<55} {'PSNR':<10} {'설명':<30}")
print("-" * 130)

for result in results:
    marker = "🔹" if "정확" in result['filename'] else "  "
    print(f"{marker} {result['filename']:<53} {result['psnr']:.2f}{'':<6} {result['description']:<30}")

print(f"\n{'='*130}")
print(f"✅ 06 폴더 기준으로 생성 완료!")
print(f"📁 {OUTPUT_DIR.name}/")
print(f"\n🎯 EXACT_06_*.png 를 기준으로 다른 파라미터들과 비교하세요!")

import subprocess
subprocess.run(['open', str(OUTPUT_DIR)])

