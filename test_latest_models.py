#!/usr/bin/env python3
"""
Phase 1-7에서 만든 보호 사진들을 최신 얼굴 인식 모델들로 테스트
목표: 현재 보호 기술이 최신 모델에도 효과가 있는지 검증
"""

import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import json
from datetime import datetime

# 설정
PROTECTED_DIR = Path("/Users/wook/Desktop/deepfake/보호사진")
ORIGINAL_IMAGE = PROTECTED_DIR / "original.jpg"
TEST_RESULTS_DIR = Path("/Users/wook/Desktop/deepfake/test_results")
TEST_RESULTS_DIR.mkdir(exist_ok=True)

def test_with_insightface():
    """InsightFace로 최신 모델들 테스트"""
    print("=" * 100)
    print("🔍 InsightFace 모델 테스트")
    print("=" * 100)

    try:
        from insightface.app import FaceAnalysis

        # 사용 가능한 모델들
        available_models = [
            ("buffalo_l", "최신 고성능 모델 (Large)"),
            ("buffalo_m", "중간 모델"),
            ("buffalo_s", "작은 모델 (빠름)"),
            ("arcface_mobilefacenet", "ArcFace Mobile"),
            ("arcface_r100", "ArcFace ResNet100"),
            ("arcface_r50", "ArcFace ResNet50"),
        ]

        results = {}

        for model_name, desc in available_models:
            try:
                print(f"\n📦 모델 로드: {model_name} - {desc}")

                # 모델 초기화
                app = FaceAnalysis(name=model_name, providers=['CPUProvider'])
                app.prepare(ctx_id=-1, det_size=(640, 640))

                # 원본 embedding
                orig_img = cv2.imread(str(ORIGINAL_IMAGE))
                if orig_img is None:
                    print(f"  ✗ 이미지 로드 실패")
                    continue

                orig_faces = app.get(orig_img)
                if not orig_faces:
                    print(f"  ✗ 원본 얼굴 검출 실패")
                    continue

                orig_emb = orig_faces[0].embedding
                print(f"  ✓ 원본 embedding: {orig_emb.shape}")

                # 각 Phase 테스트
                phase_results = {}
                for phase in range(1, 8):
                    phase_dir = PROTECTED_DIR / f"{phase:02d}"
                    if not phase_dir.exists():
                        continue

                    # 이미지 찾기
                    image_files = list(phase_dir.glob("*.png")) + list(phase_dir.glob("*.bmp"))
                    if not image_files:
                        continue

                    image_path = image_files[0]
                    prot_img = cv2.imread(str(image_path))

                    if prot_img is None:
                        continue

                    # 보호 이미지 embedding
                    prot_faces = app.get(prot_img)
                    if not prot_faces:
                        phase_results[f"Phase {phase}"] = {
                            "status": "얼굴 검출 실패",
                            "cosine": None
                        }
                        continue

                    prot_emb = prot_faces[0].embedding

                    # 코사인 유사도 계산
                    cos_sim = np.dot(orig_emb, prot_emb) / (np.linalg.norm(orig_emb) * np.linalg.norm(prot_emb))

                    success = "✓ 미인식" if cos_sim < 0.5 else "❌ 인식됨"
                    phase_results[f"Phase {phase}"] = {
                        "status": success,
                        "cosine": float(cos_sim)
                    }

                    print(f"    Phase {phase}: {cos_sim:.4f} {success}")

                results[model_name] = {
                    "description": desc,
                    "phases": phase_results
                }

            except Exception as e:
                print(f"  ⚠️  오류: {str(e)[:100]}")
                continue

        return results

    except ImportError:
        print("⚠️  insightface 또는 opencv 필요")
        return None

def test_with_deepface():
    """DeepFace로 추가 모델들 테스트"""
    print("\n" + "=" * 100)
    print("🔍 DeepFace 모델 테스트")
    print("=" * 100)

    try:
        from deepface import DeepFace

        models_to_test = [
            "VGG-Face",
            "ArcFace",
            "OpenFace",
            "FaceNet",
            "FaceNet512",
        ]

        results = {}
        orig_path = str(ORIGINAL_IMAGE)

        for model_name in models_to_test:
            try:
                print(f"\n📦 모델: {model_name}")

                phase_results = {}
                for phase in range(1, 8):
                    phase_dir = PROTECTED_DIR / f"{phase:02d}"
                    if not phase_dir.exists():
                        continue

                    image_files = list(phase_dir.glob("*.png")) + list(phase_dir.glob("*.bmp"))
                    if not image_files:
                        continue

                    prot_path = str(image_files[0])

                    try:
                        verify_result = DeepFace.verify(
                            img1_path=orig_path,
                            img2_path=prot_path,
                            model_name=model_name,
                            enforce_detection=False,
                            distance_metric="cosine"
                        )

                        distance = verify_result["distance"]
                        verified = verify_result["verified"]
                        success = "✓ 미인식" if not verified else "❌ 인식됨"

                        phase_results[f"Phase {phase}"] = {
                            "status": success,
                            "distance": float(distance)
                        }

                        print(f"    Phase {phase}: {distance:.4f} {success}")

                    except Exception as e:
                        phase_results[f"Phase {phase}"] = {
                            "status": f"오류: {str(e)[:50]}",
                            "distance": None
                        }

                results[model_name] = {
                    "phases": phase_results
                }

            except Exception as e:
                print(f"  ⚠️  {model_name} 오류: {str(e)[:100]}")
                continue

        return results

    except ImportError:
        print("⚠️  deepface 필요")
        return None

def main():
    print("\n" + "=" * 100)
    print("🚀 Phase 1-7 보호 사진 × 최신 모델 교차 테스트")
    print("=" * 100)

    # DeepFace 테스트 (더 빠름)
    deepface_results = test_with_deepface()

    # 결과 저장
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    result_file = TEST_RESULTS_DIR / f"model_comparison_{timestamp}.json"

    all_results = {
        "timestamp": timestamp,
        "deepface": deepface_results,
    }

    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n✓ 결과 저장: {result_file}")

    # 요약 출력
    print("\n" + "=" * 100)
    print("📊 결과 요약")
    print("=" * 100)

    if deepface_results:
        print("\n🔹 DeepFace 모델들:")
        for model_name, data in deepface_results.items():
            success_count = sum(1 for p in data["phases"].values()
                              if "미인식" in str(p.get("status", "")))
            total = len(data["phases"])
            print(f"\n  {model_name}: {success_count}/{total} 성공")
            for phase_name, phase_data in data["phases"].items():
                dist_str = f"{phase_data['distance']:.4f}" if phase_data['distance'] is not None else "N/A"
                print(f"    {phase_name}: {dist_str} {phase_data['status']}")

if __name__ == "__main__":
    main()
