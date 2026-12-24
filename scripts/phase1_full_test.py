#!/usr/bin/env python3
"""
Phase 1 완전 테스트: epsilon=0.20, steps=40으로 ArcFace 공략
1. 보호사진/original.jpg를 보호 처리
2. 각 스텝별 사진을 보호사진/02 폴더에 저장
3. 모든 보호된 사진을 모델로 테스트
4. 결과 분석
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
OUTPUT_DIR = PROTECTED_DIR / "02"
TEST_RESULTS_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
TEST_RESULTS_DIR.mkdir(exist_ok=True)

# Phase 1 파라미터
EPSILON = 0.20
STEPS = 40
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

def protect_image(image_path, epsilon, steps, snapshot_steps_str=""):
    """이미지 보호 처리"""
    try:
        with open(image_path, "rb") as f:
            files = {"file": f}
            data = {
                "epsilon": epsilon,
                "steps": steps,
                "use_photoguard": False,
                "target_cosine": 0.4,
                "loss_type": "cosine",
                "use_lpips": False,
                "use_smoothing": False,
                "snapshot_steps": snapshot_steps_str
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
    """Base64로 인코딩된 이미지 저장"""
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
    print("🚀 Phase 1: epsilon=0.20, steps=40 완전 테스트")
    print("=" * 100)

    # 백엔드 확인
    if not check_backend():
        print("\n❌ 백엔드 서버가 꺼져있습니다.")
        return

    # 원본 이미지 확인
    if not ORIGINAL_IMAGE.exists():
        print(f"\n❌ 원본 이미지를 찾을 수 없습니다: {ORIGINAL_IMAGE}")
        return

    print(f"\n📸 원본 이미지: {ORIGINAL_IMAGE.name}")
    print(f"⚙️  설정:")
    print(f"   - epsilon: {EPSILON}")
    print(f"   - steps: {STEPS}")
    print(f"   - threshold: {THRESHOLD}")

    # 02 폴더 생성/정리
    if OUTPUT_DIR.exists():
        print(f"\n🗑️  기존 02 폴더 정리 중...")
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"✓ 02 폴더 생성 완료: {OUTPUT_DIR}")

    # ===== STEP 1: 원본 이미지 보호 처리 =====
    print(f"\n" + "=" * 100)
    print("📝 STEP 1: 원본 이미지 보호 처리 중...")
    print("=" * 100)

    protect_result, error = protect_image(ORIGINAL_IMAGE, EPSILON, STEPS)

    if error:
        print(f"✗ 보호 처리 실패: {error}")
        return

    print(f"✓ 보호 처리 완료!")

    metrics = protect_result.get("metrics", {})
    print(f"\n📊 보호 메트릭:")

    # 코사인 유사도 (모델별)
    cosine_before = metrics.get('face_cosine_before', {})
    cosine_after = metrics.get('face_cosine_after', {})

    if isinstance(cosine_before, dict):
        for model, val in cosine_before.items():
            after_val = cosine_after.get(model, "?")
            after_str = f"{after_val:.4f}" if isinstance(after_val, (int, float)) else str(after_val)
            print(f"   - {model}: {val:.4f} → {after_str}")
    else:
        print(f"   - 코사인 유사도 (보호 전): {cosine_before}")
        print(f"   - 코사인 유사도 (보호 후): {cosine_after}")

    psnr = metrics.get('psnr', '?')
    ssim = metrics.get('ssim', '?')
    psnr_str = f"{psnr:.2f}" if isinstance(psnr, (int, float)) else str(psnr)
    ssim_str = f"{ssim:.4f}" if isinstance(ssim, (int, float)) else str(ssim)

    print(f"   - PSNR: {psnr_str}")
    print(f"   - SSIM: {ssim_str}")
    print(f"   - 처리시간: {protect_result.get('elapsed_seconds', '?')}초")

    # 최종 보호된 사진 저장
    protected_image_base64 = protect_result.get("protected_image_base64", "")
    protected_image_path = OUTPUT_DIR / "protected_final.png"

    if save_image_from_base64(protected_image_base64, protected_image_path):
        print(f"✓ 최종 보호 사진 저장: {protected_image_path.name}")
    else:
        print(f"✗ 최종 보호 사진 저장 실패")
        return

    # 스냅샷 사진들 저장
    snapshots = protect_result.get("snapshots", [])
    print(f"\n📸 스냅샷 사진 {len(snapshots)}개 저장 중...")

    for snapshot in snapshots:
        step = snapshot.get("step", "?")
        image_base64 = snapshot.get("image_base64", "")
        snapshot_path = OUTPUT_DIR / f"snapshot_step_{step:03d}.png"

        if save_image_from_base64(image_base64, snapshot_path):
            cosine = snapshot.get("face_cosine", "?")
            print(f"   ✓ Step {step:3d}: 코사인={cosine:.4f}")
        else:
            print(f"   ✗ Step {step} 저장 실패")

    # ===== STEP 2: 저장된 모든 사진 테스트 =====
    print(f"\n" + "=" * 100)
    print("🧪 STEP 2: 보호된 모든 사진 테스트 중...")
    print("=" * 100)

    # 보호된 사진 찾기
    protected_files = sorted([
        f for f in OUTPUT_DIR.iterdir()
        if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
    ])

    if not protected_files:
        print(f"❌ 보호된 이미지를 찾을 수 없습니다")
        return

    print(f"\n📁 테스트할 이미지: {len(protected_files)}개")
    for img in protected_files:
        print(f"   - {img.name}")

    # 테스트 실행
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

            # FaceNet 결과
            cosine = verify_result.get("cosine", {})
            success_per_model = verify_result.get("success_per_model", {})
            facenet_success = verify_result.get("success", False)

            # DeepFace 결과
            deepface = verify_result.get("deepface", {})
            deepface_vgg = deepface.get("VGG-Face", {})
            deepface_arcface = deepface.get("ArcFace", {})
            deepface_facenet = deepface.get("FaceNet", {})

            arcface_verified = deepface_arcface.get("verified", False)
            arcface_distance = deepface_arcface.get("distance", "?")

            # 결과 출력
            print(f"    📊 FaceNet:")
            for model, cosine_val in cosine.items():
                is_success = success_per_model.get(model, False)
                status = "✓ 미인식" if is_success else "❌ 인식됨"
                print(f"       {model}: {cosine_val:.4f} {status}")

            print(f"    🔍 DeepFace:")

            # VGG-Face
            vgg_dist = deepface_vgg.get('distance', '?')
            vgg_dist_str = f"{vgg_dist:.4f}" if isinstance(vgg_dist, (int, float)) else str(vgg_dist)
            vgg_status = '✓ 미인식' if not deepface_vgg.get('verified', True) else '❌ 인식됨'
            print(f"       VGG-Face:  {vgg_dist_str} {vgg_status}")

            # ArcFace
            arcface_dist_str = f"{arcface_distance:.4f}" if isinstance(arcface_distance, (int, float)) else str(arcface_distance)
            arcface_status = '✓ 미인식' if not arcface_verified else '❌ 인식됨'
            print(f"       ArcFace:   {arcface_dist_str} {arcface_status}")

            # FaceNet
            fn_dist = deepface_facenet.get('distance', '?')
            fn_dist_str = f"{fn_dist:.4f}" if isinstance(fn_dist, (int, float)) else str(fn_dist)
            fn_status = '✓ 미인식' if not deepface_facenet.get('verified', True) else '❌ 인식됨'
            print(f"       FaceNet:   {fn_dist_str} {fn_status}")

            # ArcFace 성공 여부 추적
            if not arcface_verified:
                arcface_success_count += 1
                print(f"    🎉 ArcFace 성공!")

            result = {
                "filename": protected_path.name,
                "status": "success",
                "facenet": {
                    "cosine": cosine,
                    "success_per_model": success_per_model,
                    "overall_success": facenet_success
                },
                "deepface": {
                    "vgg_face": deepface_vgg,
                    "arcface": deepface_arcface,
                    "facenet": deepface_facenet
                }
            }

        test_results.append(result)

    # ===== STEP 3: 결과 저장 및 분석 =====
    print(f"\n" + "=" * 100)
    print("📊 결과 저장 및 분석")
    print("=" * 100)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # JSON 저장
    json_path = TEST_RESULTS_DIR / f"phase1_result_{timestamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "phase": "Phase 1",
            "epsilon": EPSILON,
            "steps": STEPS,
            "threshold": THRESHOLD,
            "total_tests": len(protected_files),
            "arcface_success_count": arcface_success_count,
            "arcface_success_rate": f"{(arcface_success_count / len(protected_files) * 100):.1f}%",
            "results": test_results,
            "timestamp": timestamp
        }, f, indent=2, ensure_ascii=False)
    print(f"✓ JSON: {json_path}")

    # CSV 저장
    csv_path = TEST_RESULTS_DIR / f"phase1_result_{timestamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        header = [
            "사진",
            "FaceNet-VGGFace2",
            "FaceNet-CASIA",
            "FaceNet 결과",
            "DeepFace-VGGFace",
            "DeepFace-ArcFace",
            "DeepFace-FaceNet",
            "평가"
        ]
        writer.writerow(header)

        for result in test_results:
            if result["status"] == "error":
                writer.writerow([result["filename"], "오류"] + ["오류"] * 7)
            else:
                facenet = result.get("facenet", {})
                deepface = result.get("deepface", {})

                cosine = facenet.get("cosine", {})
                success_per_model = facenet.get("success_per_model", {})

                fn_vgg = cosine.get("facenet-vggface2", "-")
                fn_casia = cosine.get("facenet-casia-webface", "-")
                fn_vgg_str = f"{fn_vgg:.4f}" if isinstance(fn_vgg, float) else fn_vgg
                fn_casia_str = f"{fn_casia:.4f}" if isinstance(fn_casia, float) else fn_casia
                fn_result = "✓ 미인식" if all(success_per_model.values()) else "❌ 인식됨"

                df_vgg = deepface.get("vgg_face", {})
                df_arcface = deepface.get("arcface", {})
                df_facenet = deepface.get("facenet", {})

                df_vgg_str = f"{df_vgg.get('distance', '?'):.4f}" if "distance" in df_vgg else "오류"
                df_arcface_str = f"{df_arcface.get('distance', '?'):.4f}" if "distance" in df_arcface else "오류"
                df_facenet_str = f"{df_facenet.get('distance', '?'):.4f}" if "distance" in df_facenet else "오류"

                df_vgg_result = "❌ 인식됨" if df_vgg.get("verified") else ("✓ 미인식" if "verified" in df_vgg else "?")
                df_arcface_result = "❌ 인식됨" if df_arcface.get("verified") else ("✓ 미인식" if "verified" in df_arcface else "?")
                df_facenet_result = "❌ 인식됨" if df_facenet.get("verified") else ("✓ 미인식" if "verified" in df_facenet else "?")

                if fn_result == "✓ 미인식" and df_arcface_result == "✓ 미인식":
                    overall = "✅ 완벽 보호"
                elif df_arcface_result == "✓ 미인식":
                    overall = "⚠️  ArcFace만 보호"
                else:
                    overall = "❌ 보호 실패"

                row = [
                    result["filename"],
                    fn_vgg_str,
                    fn_casia_str,
                    fn_result,
                    df_vgg_str,
                    df_arcface_str,
                    df_facenet_str,
                    overall
                ]
                writer.writerow(row)

    print(f"✓ CSV: {csv_path}")

    # ===== 최종 통계 =====
    print(f"\n" + "=" * 100)
    print("📈 최종 결과")
    print("=" * 100)

    total = len([r for r in test_results if r["status"] == "success"])

    facenet_success_count = sum(
        1 for r in test_results
        if r["status"] == "success"
        and all(r.get("facenet", {}).get("success_per_model", {}).values())
    )

    deepface_vgg_success = sum(
        1 for r in test_results
        if r["status"] == "success"
        and not r.get("deepface", {}).get("vgg_face", {}).get("verified", True)
    )

    deepface_arcface_success = sum(
        1 for r in test_results
        if r["status"] == "success"
        and not r.get("deepface", {}).get("arcface", {}).get("verified", True)
    )

    both_success = sum(
        1 for r in test_results
        if r["status"] == "success"
        and all(r.get("facenet", {}).get("success_per_model", {}).values())
        and not r.get("deepface", {}).get("arcface", {}).get("verified", True)
    )

    print(f"\n총 테스트: {total}개")
    print(f"\n🔹 FaceNet 보호 성공: {facenet_success_count}/{total} ({facenet_success_count/total*100:.1f}%)")
    print(f"🔹 DeepFace-VGG-Face 보호 성공: {deepface_vgg_success}/{total} ({deepface_vgg_success/total*100:.1f}%)")
    print(f"🔹 DeepFace-ArcFace 보호 성공: {arcface_success_count}/{total} ({arcface_success_count/total*100:.1f}%)")
    print(f"🔹 둘 다 보호 성공: {both_success}/{total} ({both_success/total*100:.1f}%)")

    print(f"\n" + "=" * 100)
    if arcface_success_count > 0:
        print(f"🎉 ArcFace {arcface_success_count}개 사진에서 성공했습니다! Phase 1 성공! 🎉")
    else:
        print(f"⚠️  ArcFace 공략 실패. Phase 2로 진행 필요 (각도 기반 손실 + 다중 모델)")

    print(f"\n📁 저장 위치: {TEST_RESULTS_DIR}")
    print(f"📁 보호 사진 폴더: {OUTPUT_DIR}")
    print("=" * 100)

if __name__ == "__main__":
    main()
