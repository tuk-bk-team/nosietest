"""
verify_transfer_batch.py
-------------------------------------------------------------
verify_transfer.py를 여러 장(스텝별 스냅샷 전부)에 대해 한 번에 돌리는 버전.

프론트에서 다운로드한 "protected_step_5.png", "protected_step_10.png", ...,
"protected_step_30.png" (그리고 최종본 "protected_xxx.png")을 전부 같은
폴더에 모아두고, original 사진 하나와 각각 비교해서 표로 보여줍니다.

사용법 (verify_venv 활성화한 상태로, backend 쓰던 그 deepface venv):
  cd ~/Desktop/deepfake
  python3 verify_transfer_batch.py --original original.jpeg --dir downloads_test

폴더(--dir)에 있는 "*.png" 파일을 전부 스캔해서, 파일명에 "step_N"이 있으면
스텝 번호로 인식해 정렬합니다. 없으면(최종본 등) "final"로 표시합니다.
"""
import argparse
import glob
import os
import re

from deepface import DeepFace

# 공격에 쓴 facenet 계열 말고, 전혀 다른 아키텍처들로만 테스트 (전이성 검증)
MODELS = ["VGG-Face", "ArcFace", "Dlib", "SFace"]


def extract_step(filename: str):
    """파일명에서 'step_5', 'step_10' 같은 패턴을 찾아 스텝 번호를 뽑아냅니다.
    못 찾으면 None을 돌려주고(최종본 사진으로 간주), 정렬할 때는 맨 뒤로 보냅니다."""
    m = re.search(r"step[_-]?(\d+)", filename, re.IGNORECASE)
    return int(m.group(1)) if m else None


def main():
    parser = argparse.ArgumentParser(description="여러 보호 사진을 한 번에 얼굴인식 모델로 검증")
    parser.add_argument("--original", type=str, required=True, help="원본 사진 경로")
    parser.add_argument("--dir", type=str, default=".", help="보호된 사진(.png)들이 들어있는 폴더")
    parser.add_argument("--pattern", type=str, default="*.png", help="검사할 파일 패턴 (기본 *.png)")
    parser.add_argument(
        "--detector-backend",
        type=str,
        default="opencv",
        help="얼굴 검출 방식 (기본 opencv). 지금 사진들은 전체 사진(배경 포함)이라 "
        "'skip'을 쓰면 얼굴이 아니라 사진 전체를 그대로 비교해버려서 거리값이 "
        "의미 없이 작게 나옵니다. opencv가 에러나면 'mtcnn', 'retinaface', "
        "'mediapipe' 중 하나로 바꿔서 시도해보세요.",
    )
    args = parser.parse_args()

    candidates = sorted(glob.glob(os.path.join(args.dir, args.pattern)))
    if not candidates:
        print(f"[경고] '{args.dir}' 폴더에서 '{args.pattern}' 패턴에 맞는 파일을 못 찾았습니다.")
        return

    # 스텝 번호 기준으로 정렬 (없는 건 맨 뒤 = 최종본으로 취급)
    candidates.sort(key=lambda p: (extract_step(os.path.basename(p)) is None, extract_step(os.path.basename(p)) or 0))

    print(f"원본: {args.original}")
    print(f"검사할 사진 {len(candidates)}장: {[os.path.basename(c) for c in candidates]}")
    print("=" * 70)

    # summary[파일명][모델명] = "성공" / "실패" / "오류"
    summary = {}

    for img_path in candidates:
        label = os.path.basename(img_path)
        step = extract_step(label)
        step_str = f"스텝 {step}" if step is not None else "최종본/기타"
        print(f"\n[{step_str}] {label}")
        print(f"{'모델':<12} {'판정':<14} {'거리':<10} {'임계값'}")
        print("-" * 50)

        summary[label] = {}
        for model_name in MODELS:
            try:
                result = DeepFace.verify(
                    img1_path=args.original,
                    img2_path=img_path,
                    model_name=model_name,
                    enforce_detection=False,  # 검출 실패해도 멈추지 않고 전체 사진으로 대체
                    detector_backend=args.detector_backend,
                )
                success = not result["verified"]  # 방어 성공 = "다른 사람"으로 인식됨
                verdict = "동일인 (방어실패)" if result["verified"] else "다른사람 (방어성공)"
                print(f"{model_name:<12} {verdict:<14} {result['distance']:<10.4f} {result['threshold']}")
                summary[label][model_name] = "성공" if success else "실패"
            except Exception as e:  # noqa: BLE001
                print(f"{model_name:<12} 오류: {e}")
                if e.__cause__ is not None:
                    print(f"  -> 진짜 원인: {e.__cause__!r}")
                summary[label][model_name] = "오류"

    # --- 전체 요약표 (한눈에 비교) ---
    print("\n" + "=" * 70)
    print("전체 요약 (방어 성공/실패/오류 — 스텝이 올라갈수록 '성공'이 늘어나야 정상)")
    print("=" * 70)
    header = f"{'파일':<28}" + "".join(f"{m:<12}" for m in MODELS)
    print(header)
    print("-" * len(header))
    for label, per_model in summary.items():
        row = f"{label:<28}" + "".join(f"{per_model.get(m, '-'):<12}" for m in MODELS)
        print(row)


if __name__ == "__main__":
    main()
