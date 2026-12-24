#!/usr/bin/env python3
"""
Phase 8: 최적 Epsilon별 보호 사진 생성
모든 epsilon 값에 대해 보호된 사진을 생성하고 08 폴더에 저장
"""

import requests
import json
import base64
import io
from pathlib import Path
from PIL import Image
import time

# 설정
BACKEND_URL = "http://localhost:8000"
PROTECTED_DIR = Path("/Users/wook/Desktop/deepfake/보호사진")
ORIGINAL_IMAGE = PROTECTED_DIR / "original.jpg"
OUTPUT_DIR = PROTECTED_DIR / "08"
OUTPUT_DIR.mkdir(exist_ok=True)

# Epsilon 값들
EPSILON_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
STEPS = 300
LOSS_TYPE = "cosine"
ATTACK_TYPE = "c&w"

print("=" * 100)
print("🖼️ Phase 8: 모든 Epsilon 보호 사진 생성")
print("=" * 100)

def protect_image(epsilon):
    """이미지 보호 처리"""
    try:
        with open(ORIGINAL_IMAGE, "rb") as f:
            files = {"file": f}
            data = {
                "epsilon": epsilon,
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
            return None, f"HTTP {resp.status_code}"

        return resp.json(), None
    except Exception as e:
        return None, str(e)

print(f"\n📊 설정:")
print(f"   Epsilon: {EPSILON_VALUES}")
print(f"   Steps: {STEPS}")
print(f"   Attack: {ATTACK_TYPE}")
print(f"   Output: {OUTPUT_DIR}\n")

# 기존 파일 정리
print("🗑️  기존 파일 정리 중...")
for f in OUTPUT_DIR.glob("*.png"):
    f.unlink()
print("✓ 완료\n")

# 메인 루프
results = {}

for i, epsilon in enumerate(EPSILON_VALUES, 1):
    print(f"[{i}/{len(EPSILON_VALUES)}] Epsilon = {epsilon}")
    
    # 보호 처리
    print(f"  ⏳ 보호 처리 중...", end=" ", flush=True)
    t0 = time.time()
    protect_result, error = protect_image(epsilon)
    elapsed = time.time() - t0
    
    if error:
        print(f"✗ 실패: {error}")
        results[epsilon] = {"status": "error", "error": error}
        continue
    
    print(f"✓ ({elapsed:.1f}초)")
    
    # 메트릭
    metrics = protect_result.get("metrics", {})
    protected_b64 = protect_result.get("protected_image_base64", "")
    
    # 이미지 저장
    try:
        image_data = base64.b64decode(protected_b64)
        image = Image.open(io.BytesIO(image_data))
        
        output_path = OUTPUT_DIR / f"epsilon_{epsilon:.1f}.png"
        image.save(output_path)
        
        psnr = metrics.get('psnr')
        ssim = metrics.get('ssim')
        psnr_str = f"{psnr:.2f}" if isinstance(psnr, (int, float)) else "?"
        ssim_str = f"{ssim:.4f}" if isinstance(ssim, (int, float)) else "?"
        
        print(f"  💾 저장: {output_path.name}")
        print(f"     PSNR: {psnr_str} dB, SSIM: {ssim_str}")
        
        results[epsilon] = {
            "status": "success",
            "file": output_path.name,
            "psnr": psnr,
            "ssim": ssim
        }
        
    except Exception as e:
        print(f"  ✗ 저장 실패: {e}")
        results[epsilon] = {"status": "save_error", "error": str(e)}

# 요약
print(f"\n{'='*100}")
print("📊 생성 완료")
print(f"{'='*100}\n")

print(f"{'Epsilon':<12} {'PSNR':<12} {'SSIM':<12} {'파일':<30}")
print("-" * 100)

for eps in EPSILON_VALUES:
    if eps in results:
        result = results[eps]
        if result.get("status") == "success":
            psnr = f"{result['psnr']:.2f}" if result.get('psnr') else "?"
            ssim = f"{result['ssim']:.4f}" if result.get('ssim') else "?"
            file = result.get('file', '?')
            print(f"{eps:<12.1f} {psnr:<12} {ssim:<12} {file:<30}")
        else:
            print(f"{eps:<12.1f} {'(오류)':<12}")

print(f"\n✓ 모든 사진이 이 폴더에 저장되었습니다:")
print(f"  📁 {OUTPUT_DIR}")
print(f"\n💡 Finder에서 열기:")
print(f"  open {OUTPUT_DIR}")

