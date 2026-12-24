#!/usr/bin/env python3
"""
Phase 8D: 최고 성능 보호 사진 생성 및 저장
"""

import requests
import json
import base64
import io
from pathlib import Path
from PIL import Image

BACKEND_URL = "http://localhost:8000"
PROTECTED_DIR = Path("/Users/wook/Desktop/deepfake/보호사진")
ORIGINAL_IMAGE = PROTECTED_DIR / "original.jpg"
OUTPUT_DIR = PROTECTED_DIR / "09"
OUTPUT_DIR.mkdir(exist_ok=True)

# 최고 성능 파라미터
EPSILON = 0.35
STEPS = 250
ATTACK_TYPE = "pgd"
LOSS_TYPE = "cosine"

print(f"🎯 최고 성능 보호 사진 생성")
print(f"   Epsilon: {EPSILON}, Steps: {STEPS}")
print(f"   Attack: {ATTACK_TYPE.upper()} (저주파)")
print()

# 보호 처리
print(f"⏳ 보호 처리 중...", end=" ", flush=True)

try:
    with open(ORIGINAL_IMAGE, "rb") as f:
        files = {"file": f}
        data = {
            "epsilon": EPSILON,
            "steps": STEPS,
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
        print(f"✗ 실패: HTTP {resp.status_code}")
        exit(1)

    result = resp.json()
    print(f"✓")

except Exception as e:
    print(f"✗ 실패: {e}")
    exit(1)

# 이미지 저장
metrics = result.get("metrics", {})
protected_b64 = result.get("protected_image_base64", "")

try:
    image_data = base64.b64decode(protected_b64)
    image = Image.open(io.BytesIO(image_data))
    
    output_path = OUTPUT_DIR / f"BEST_eps{EPSILON}_steps{STEPS}.png"
    image.save(output_path)
    
    print(f"✓ 저장 완료: {output_path.name}")
    print(f"\n📊 메트릭:")
    print(f"   PSNR: {metrics.get('psnr', 0):.2f} dB")
    print(f"   SSIM: {metrics.get('ssim', 0):.4f}")
    
    print(f"\n💾 폴더: {OUTPUT_DIR}")
    print(f"✓ 준비 완료! Finder에서 열기:")
    print(f"  open {OUTPUT_DIR}")
    
except Exception as e:
    print(f"✗ 저장 실패: {e}")
    exit(1)

