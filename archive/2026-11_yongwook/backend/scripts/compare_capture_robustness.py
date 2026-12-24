"""
scripts/compare_capture_robustness.py
--------------------------------------------------------------------------
"보호 적용 직후 사진(before)"과 "그 사진을 화면에 띄워서 캡처(스크린샷)해
다시 저장한 사진(after)"을 비교해서, 캡처 과정이 섭동을 얼마나 약화시키는지
직접 측정하는 스크립트입니다.

측정하는 것 2가지:
  1) 얼굴 인식 관점: 원본(original, 선택) / before / after 세 장을 각각
     얼굴 인식 앙상블 모델에 통과시켜서 임베딩을 뽑고, 코사인 유사도를 비교.
     -> "캡처 후에도 원본 identity와 여전히 멀리 떨어져 있는지"가 핵심.
  2) 화질(픽셀) 관점: before와 after 사이의 PSNR/SSIM을 측정해서 캡처가
     픽셀을 얼마나 바꿔놨는지 수치로 확인.

사용법 (backend/ 폴더에서, venv 활성화한 상태로):
  python3 scripts/compare_capture_robustness.py \
      --before results/combined_protected.png \
      --after captured_screenshot.png \
      --original dex.jpeg

  (--original은 선택입니다. 없으면 before-vs-after 비교만 하고,
   "원본 identity 대비 얼마나 떨어져 있는지"는 생략됩니다.)
"""

import argparse
import os
import sys

# backend/ 를 기준으로 app 패키지를 import할 수 있도록 경로를 추가합니다.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN

from app.face_detect import crop_face_with_box, extract_face_tensor, save_side_by_side, tensor_to_uint8
from app.metrics import compute_psnr, compute_ssim_simple
from app.models.face_models import load_face_ensemble
from app.attacks.recognition_ensemble import compute_original_embeddings


def load_face_embedding(image_path: str, mtcnn: MTCNN, face_models, label: str):
    """사진 경로 하나를 받아서, 얼굴을 찾아 크롭하고, 앙상블 모델들의 임베딩을 계산합니다.

    반환값: (face_tensor, {모델이름: 임베딩 텐서}, uint8 얼굴 이미지 - 시각 비교용)
    """
    print(f"  [{label}] 이미지 불러오는 중: {image_path}")
    img = Image.open(image_path).convert("RGB")

    crop_box, prob = crop_face_with_box(img, mtcnn)
    print(f"    -> 얼굴 검출 성공 (확신도 {prob:.3f}), 크롭 영역: {crop_box}")

    face_tensor = extract_face_tensor(img, crop_box)
    embeddings = {}
    for fm, emb in zip(face_models, compute_original_embeddings(face_tensor, face_models)):
        embeddings[fm.name] = emb

    return face_tensor, embeddings, tensor_to_uint8(face_tensor)


def cosine_between(emb_a: dict, emb_b: dict) -> dict:
    """모델별 임베딩 딕셔너리 두 개를 받아서, 모델별 코사인 유사도를 계산합니다."""
    result = {}
    for name in emb_a:
        cos = (emb_a[name] * emb_b[name]).sum(dim=1).item()
        result[name] = cos
    return result


def interpret(cos: float, threshold: float) -> str:
    """코사인 유사도 숫자를 '보호 효과가 유지되는지' 사람이 읽을 말로 바꿔줍니다."""
    if cos < threshold:
        return f"보호 효과 유지 (임계값 {threshold} 미만 -> 여전히 다른 사람으로 인식될 가능성 높음)"
    return f"보호 효과 약화/무력화 의심 (임계값 {threshold} 이상 -> 원본 identity와 다시 가까워짐)"


def main():
    parser = argparse.ArgumentParser(description="캡처(스크린샷) 전/후 보호 효과 비교 스크립트")
    parser.add_argument("--before", type=str, required=True, help="보호 적용 직후 사진 (캡처 전)")
    parser.add_argument("--after", type=str, required=True, help="캡처해서 다시 저장한 사진 (캡처 후)")
    parser.add_argument("--original", type=str, default=None, help="보호 적용 전 원본 사진 (선택)")
    parser.add_argument("--threshold", type=float, default=0.5, help="보호 성공 판단 기준 코사인 유사도 (기본 0.5)")
    parser.add_argument("--outdir", type=str, default="results", help="비교 이미지 저장 폴더")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("[1/3] 얼굴 인식 앙상블 모델 불러오는 중...")
    face_models = load_face_ensemble(device="cpu")
    mtcnn = MTCNN(image_size=160, margin=14, device="cpu")
    print(f"  -> {[m.name for m in face_models]}")

    print("\n[2/3] 이미지별 얼굴 검출 + 임베딩 계산 중...")
    before_tensor, before_emb, before_face_u8 = load_face_embedding(args.before, mtcnn, face_models, "before(캡처 전)")
    after_tensor, after_emb, after_face_u8 = load_face_embedding(args.after, mtcnn, face_models, "after(캡처 후)")

    original_emb = None
    if args.original:
        _, original_emb, _ = load_face_embedding(args.original, mtcnn, face_models, "original(원본)")

    print("\n[3/3] 결과 비교 중...")
    print("\n" + "=" * 70)
    print("결과 요약")
    print("=" * 70)

    # --- 얼굴 인식 관점: 코사인 유사도 비교 ---
    print("\n[얼굴 인식 임베딩 비교]")
    before_after_cos = cosine_between(before_emb, after_emb)
    for name, cos in before_after_cos.items():
        print(f"  [{name}] before(캡처 전) vs after(캡처 후) 코사인 유사도: {cos:.4f}")
        print(f"    -> 값이 1에 가까울수록 '캡처가 거의 안 바꿨다', 0에 가까울수록 '캡처가 많이 바꿨다'는 뜻")

    if original_emb is not None:
        print()
        orig_before_cos = cosine_between(original_emb, before_emb)
        orig_after_cos = cosine_between(original_emb, after_emb)
        for name in orig_before_cos:
            b, a = orig_before_cos[name], orig_after_cos[name]
            print(f"  [{name}] 원본 대비 코사인 유사도: before={b:.4f} -> after={a:.4f} (변화량 {a - b:+.4f})")
            print(f"    before: {interpret(b, args.threshold)}")
            print(f"    after : {interpret(a, args.threshold)}")

    # --- 화질(픽셀) 관점: PSNR/SSIM ---
    print("\n[화질(픽셀) 비교 - 얼굴 크롭 영역 기준]")
    # 캡처 과정에서 해상도가 달라질 수 있어 크기를 맞춰줍니다.
    if before_face_u8.shape != after_face_u8.shape:
        after_face_u8 = np.array(
            Image.fromarray(after_face_u8).resize(
                (before_face_u8.shape[1], before_face_u8.shape[0]), Image.BILINEAR
            )
        )
        print("  (주의: before/after 얼굴 크롭 크기가 달라 after를 before 크기로 리사이즈한 뒤 비교했습니다)")

    psnr = compute_psnr(before_face_u8, after_face_u8)
    ssim = compute_ssim_simple(before_face_u8, after_face_u8)
    print(f"  PSNR: {psnr:.2f} dB (낮을수록 캡처가 픽셀을 많이 바꿨다는 뜻)")
    print(f"  SSIM: {ssim:.4f} (1에서 멀어질수록 구조적으로 많이 바뀌었다는 뜻)")

    # --- 비교 이미지 저장 (얼굴 크롭만, 나란히) ---
    out_path = os.path.join(args.outdir, "capture_robustness_comparison.png")
    save_side_by_side(before_face_u8, after_face_u8, out_path)
    print(f"\n비교 이미지 저장됨: {out_path} (왼쪽: 캡처 전 | 가운데: 캡처 후 | 오른쪽: 차이 증폭)")

    print("\n" + "=" * 70)
    print("해석 가이드")
    print("=" * 70)
    print(
        "- before-vs-after 코사인 유사도가 1에 가깝다면: 캡처가 섭동을 거의 건드리지 못함 (보호 효과 그대로 유지)\n"
        "- before-vs-after 코사인 유사도가 낮다면: 캡처가 섭동을 크게 바꿔놓음 (단, 이게 '보호가 더 강해진 것'인지\n"
        "  '보호가 무력화된 것'인지는 original과 비교해야 알 수 있음 -> --original을 꼭 같이 넣어서 확인할 것)\n"
        "- 궁극적으로 중요한 건 'original 대비 after의 코사인 유사도'가 threshold 밑으로 유지되는지입니다."
    )


if __name__ == "__main__":
    main()
