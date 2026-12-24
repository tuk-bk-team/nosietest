#!/usr/bin/env python3
"""
DeepFace + FaceNet 비교: 보호된 사진들을 원본과 비교
백엔드 /verify 엔드포인트를 사용 (include_deepface=true)
"""

import json
import csv
from pathlib import Path
from datetime import datetime
import requests

# 설정
BACKEND_URL = "http://localhost:8000"
IMAGE_FOLDER = Path("/Users/wook/Desktop/deepfake/보호사진/01")
OUTPUT_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# 원본 이미지
ORIGINAL_IMAGE = IMAGE_FOLDER / "jyh1.jpg"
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

def verify_images(original_path, candidate_path, threshold=0.5, include_deepface=True):
    """두 이미지 비교: 원본 vs 보호된 사진 (FaceNet + DeepFace)"""
    try:
        with open(original_path, "rb") as f1, open(candidate_path, "rb") as f2:
            files = {
                "original_file": f1,
                "candidate_file": f2
            }
            data = {
                "threshold": threshold,
                "include_deepface": include_deepface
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

def main():
    print("=" * 100)
    print("🔍 FaceNet + DeepFace 보호된 사진 비교 분석")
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
    print(f"🔑 임계값 (FaceNet): {THRESHOLD}")
    print(f"📐 검증 모델:")
    print(f"   1️⃣  FaceNet (VGGFace2, CASIA-WebFace)")
    print(f"   2️⃣  DeepFace (VGG-Face, ArcFace, FaceNet)")

    # 보호된 사진 찾기
    protected_files = sorted([
        f for f in IMAGE_FOLDER.iterdir()
        if f.name.startswith("protected_") and f.suffix.lower() in ['.png', '.jpg', '.jpeg']
    ])

    if not protected_files:
        print(f"\n❌ 보호된 이미지를 찾을 수 없습니다")
        return

    print(f"\n📁 보호된 이미지: {len(protected_files)}개")
    for img in protected_files:
        print(f"   - {img.name}")

    # 테스트 실행
    print(f"\n" + "=" * 100)
    print("🧪 검증 시작 (FaceNet + DeepFace 모두 수행)")
    print("=" * 100)

    results = []

    for i, protected_path in enumerate(protected_files, 1):
        print(f"\n[{i}/{len(protected_files)}] {protected_path.name}")
        print(f"  → 검증 중...", end=" ", flush=True)

        verify_result, error = verify_images(ORIGINAL_IMAGE, protected_path, THRESHOLD, include_deepface=True)

        if error:
            print(f"✗ 오류: {error}")
            result = {
                "filename": protected_path.name,
                "status": "error",
                "error": error
            }
        else:
            # FaceNet 결과
            cosine = verify_result.get("cosine", {})
            success_per_model = verify_result.get("success_per_model", {})
            facenet_success = verify_result.get("success", False)

            # DeepFace 결과
            deepface = verify_result.get("deepface", {})
            deepface_success = all(
                not v.get("verified", True)
                for v in deepface.values()
                if "error" not in v
            )

            print(f"✓ 완료")

            # FaceNet 출력
            print(f"    📊 FaceNet:")
            for model, cosine_val in cosine.items():
                is_success = success_per_model.get(model, False)
                status = "✓ 미인식" if is_success else "❌ 인식됨"
                print(f"       {model}: {cosine_val:.4f} {status}")

            # DeepFace 출력
            if deepface:
                print(f"    🔍 DeepFace:")
                for model, result_dict in deepface.items():
                    if "error" in result_dict:
                        print(f"       {model}: ⚠️  오류")
                    else:
                        verified = result_dict.get("verified", False)
                        distance = result_dict.get("distance", "?")
                        status = "❌ 인식됨" if verified else "✓ 미인식"
                        print(f"       {model}: {distance:.4f} {status}")

            result = {
                "filename": protected_path.name,
                "status": "success",
                "facenet": {
                    "cosine": cosine,
                    "success_per_model": success_per_model,
                    "overall_success": facenet_success
                },
                "deepface": deepface
            }

        results.append(result)

    # 결과 저장
    print(f"\n" + "=" * 100)
    print("📊 결과 저장 중...")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # JSON 저장
    json_path = OUTPUT_DIR / f"facenet_deepface_comparison_{timestamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "original": ORIGINAL_IMAGE.name,
            "facenet_threshold": THRESHOLD,
            "results": results
        }, f, indent=2, ensure_ascii=False)
    print(f"✓ JSON: {json_path}")

    # CSV 저장
    csv_path = OUTPUT_DIR / f"facenet_deepface_comparison_{timestamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        header = [
            "보호된 사진",
            "FaceNet-VGGFace2",
            "FaceNet-CASIA",
            "FaceNet 결과",
            "DeepFace-VGGFace",
            "DeepFace-ArcFace",
            "DeepFace-FaceNet",
            "DeepFace 결과",
            "전체 평가"
        ]
        writer.writerow(header)

        for result in results:
            if result["status"] == "error":
                writer.writerow([result["filename"], "오류"] + ["오류"] * 8)
            else:
                facenet = result.get("facenet", {})
                deepface = result.get("deepface", {})

                cosine = facenet.get("cosine", {})
                success_per_model = facenet.get("success_per_model", {})
                facenet_success = facenet.get("overall_success", False)

                # FaceNet 값
                fn_vgg = cosine.get("facenet-vggface2", "-")
                fn_casia = cosine.get("facenet-casia-webface", "-")
                fn_result = "✓ 미인식" if all(success_per_model.values()) else "❌ 인식됨"

                fn_vgg_str = f"{fn_vgg:.4f}" if isinstance(fn_vgg, float) else fn_vgg
                fn_casia_str = f"{fn_casia:.4f}" if isinstance(fn_casia, float) else fn_casia

                # DeepFace 값
                df_vgg = deepface.get("VGG-Face", {})
                df_arcface = deepface.get("ArcFace", {})
                df_facenet = deepface.get("FaceNet", {})

                df_vgg_str = f"{df_vgg.get('distance', '?'):.4f}" if "distance" in df_vgg else "오류"
                df_arcface_str = f"{df_arcface.get('distance', '?'):.4f}" if "distance" in df_arcface else "오류"
                df_facenet_str = f"{df_facenet.get('distance', '?'):.4f}" if "distance" in df_facenet else "오류"

                df_vgg_result = "❌ 인식됨" if df_vgg.get("verified") else ("✓ 미인식" if "verified" in df_vgg else "?")
                df_arcface_result = "❌ 인식됨" if df_arcface.get("verified") else ("✓ 미인식" if "verified" in df_arcface else "?")
                df_facenet_result = "❌ 인식됨" if df_facenet.get("verified") else ("✓ 미인식" if "verified" in df_facenet else "?")

                # 전체 평가
                facenet_protected = all(success_per_model.values()) if success_per_model else False
                deepface_protected = all(
                    not v.get("verified", True)
                    for v in deepface.values()
                    if "error" not in v
                )

                if facenet_protected and deepface_protected:
                    overall = "✅ 완벽 보호"
                elif facenet_protected or deepface_protected:
                    overall = "⚠️  부분 보호"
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
                    f"{df_vgg_result} / {df_arcface_result} / {df_facenet_result}",
                    overall
                ]
                writer.writerow(row)

    print(f"✓ CSV: {csv_path}")

    # 통계
    print(f"\n" + "=" * 100)
    print("📈 최종 통계")
    print("=" * 100)

    total = len([r for r in results if r["status"] == "success"])

    facenet_protected_count = sum(
        1 for r in results
        if r["status"] == "success"
        and all(r.get("facenet", {}).get("success_per_model", {}).values())
    )

    deepface_protected_count = 0
    for r in results:
        if r["status"] == "success":
            df = r.get("deepface", {})
            if all(not v.get("verified", True) for v in df.values() if "error" not in v):
                deepface_protected_count += 1

    both_protected = sum(
        1 for r in results
        if r["status"] == "success"
        and all(r.get("facenet", {}).get("success_per_model", {}).values())
        and all(not v.get("verified", True) for v in r.get("deepface", {}).values() if "error" not in v)
    )

    print(f"\n총 테스트: {total}개")
    print(f"\n🔹 FaceNet만 보호 성공: {facenet_protected_count}/{total}")
    print(f"🔹 DeepFace만 보호 성공: {deepface_protected_count}/{total}")
    print(f"🔹 둘 다 보호 성공: {both_protected}/{total} 🎉")

    if both_protected == total:
        print(f"\n🎉🎉🎉 모든 사진에서 FaceNet과 DeepFace 모두 얼굴인식이 성공적으로 차단되었습니다!")

    print("\n✅ 분석 완료!")
    print(f"결과 폴더: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
