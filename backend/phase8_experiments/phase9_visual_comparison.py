#!/usr/bin/env python3
"""
Phase 9: 시각 비교를 위한 파라미터 미세조정
Phase 6,7 품질(깔끔함) 유지하면서 파라미터 변경
파일 이름 = 테스트한 파라미터 (육안 비교 용이)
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
OUTPUT_DIR = PROTECTED_DIR / "10_visual_comparison"
OUTPUT_DIR.mkdir(exist_ok=True)

# Phase 6,7 기반 미세조정
CONFIGS = [
    # (epsilon, steps, description)
    (0.3, 150, "약한 공격 1"),
    (0.3, 200, "약한 공격 2"),
    (0.35, 150, "약한-중간 1"),
    (0.35, 200, "약한-중간 2"),
    (0.4, 150, "중간 공격 1"),
    (0.4, 200, "중간 공격 2 (Phase6,7 기준)"),
    (0.45, 200, "중간-강 공격 1"),
    (0.5, 200, "중간-강 공격 2"),
    (0.4, 250, "중간 공격 + 많은 steps"),
    (0.4, 175, "중간 공격 + 적은 steps"),
]

ATTACK_TYPE = "pgd"  # Phase 6,7과 동일 (저주파)
LOSS_TYPE = "cosine"

print("=" * 130)
print("🎨 Phase 9: 시각 비교 (파라미터 미세조정, 파일명 = 파라미터)")
print("=" * 130)
print(f"\n📊 설정:")
print(f"   Attack: {ATTACK_TYPE.upper()} (저주파, Phase 6,7과 동일)")
print(f"   총 {len(CONFIGS)}개 조합 테스트")
print(f"   Output: {OUTPUT_DIR.name}")
print(f"   파일 이름: epsilon_X.XX_stepsYYY.png\n")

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

print(f"{'='*130}")
print("🖼️  사진 생성 중\n")

results = []

for i, (epsilon, steps, desc) in enumerate(CONFIGS, 1):
    filename = f"epsilon_{epsilon:.2f}_steps{steps:03d}.png"
    
    print(f"[{i:2d}/{len(CONFIGS)}] {filename}")
    print(f"        ({desc})", end=" ", flush=True)
    
    # 보호 처리
    t0 = time.time()
    protect_result, error = protect_image(epsilon, steps)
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
        
        print(f"✓ ({elapsed:.0f}s | PSNR {psnr:.2f} dB)")
        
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

print(f"{'파일명':<40} {'PSNR':<10} {'SSIM':<10} {'설명':<30}")
print("-" * 130)

for result in results:
    print(f"{result['filename']:<40} {result['psnr']:.2f}{'':<6} {result['ssim']:.4f}{'':<5} {result['description']:<30}")

print(f"\n📁 모든 사진이 저장되었습니다:")
print(f"   {OUTPUT_DIR}")
print(f"\n💡 비교 방법:")
print(f"   1. Finder에서 Cover Flow 보기 (⌘4)")
print(f"   2. 화살표로 이동하며 각 파라미터의 시각적 영향 확인")
print(f"   3. 파일명 = 테스트한 파라미터")
print(f"\n🎯 Phase 6,7 기준 (epsilon_0.40_steps0200.png)과 비교하세요!")

import subprocess
subprocess.run(['open', str(OUTPUT_DIR)])

