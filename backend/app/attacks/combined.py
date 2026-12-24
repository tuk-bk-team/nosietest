"""
app/attacks/combined.py
--------------------------------------------------------------------------
"하나의 사진에 LowKey(얼굴 인식 회피) + PhotoGuard(생성모델 편집 방해)를
동시에 적용" 하는 결합 파이프라인.

핵심 아이디어 (대화에서 정리했던 내용 그대로 구현):
  - 모델은 합치지 않습니다. 얼굴 인식 모델 앙상블(2개)과 PhotoGuard용 VAE,
    총 3개의 서로 다른 사전학습 모델을 "그대로" 불러와서 동시에 켜놓습니다.
  - 최적화 대상은 모델이 아니라 "사진 전체에 걸리는 섭동(delta) 하나"입니다.
  - 매 스텝마다: 섭동이 적용된 사진에서
      ① 얼굴 부분만 잘라 앙상블 모델들에 통과시켜 "인식 회피" 손실을 구하고
      ② 사진 전체를 VAE에 통과시켜 "편집 방해" 손실을 구한 뒤
    두 손실을 가중합(weighted sum)해서 하나의 loss로 만들고, 그 loss 기준으로
    delta 하나만 업데이트합니다.

해상도에 대한 중요한 메모:
  얼굴 인식 모델은 160x160 "얼굴 크롭"만 보고, PhotoGuard의 VAE는 보통
  512x512 "전체 사진"을 봅니다. 이 둘을 한 섭동으로 동시에 공격하기 위해,
  전체 사진을 적당한 "작업 해상도"(기본 768px)로 리사이즈한 뒤 그 위에서
  섭동을 계산하고, 얼굴 영역은 그 안에서 미분 가능하게(슬라이싱 + 리사이즈)
  잘라내 앙상블에 넣고, 전체 이미지는 512x512로 미분 가능하게 리사이즈해서
  VAE에 넣습니다. 슬라이싱/리사이즈 모두 PyTorch 연산이라 역전파가 끊기지
  않고 delta까지 그대로 흘러갑니다.

PhotoGuard(VAE)가 네트워크 문제로 로드되지 않으면, 자동으로 "앙상블 공격만"
수행하는 모드로 내려가고 그 사실을 결과에 명시합니다 - 전체 파이프라인이
중간에 죽지 않고 항상 결과를 내주도록 하기 위함입니다.
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from facenet_pytorch import MTCNN

from app.attacks.recognition_ensemble import (
    compute_original_embeddings,
    ensemble_cosine_loss,
    ensemble_feature_distance_loss,
    ensemble_angular_loss,
    gaussian_blur_image,
    make_gaussian_kernel,
)
from app.attacks.generation_photoguard import (
    VAE_WORKING_SIZE,
    encode_latent_mean,
)
from app.face_detect import crop_face_with_box
from app.metrics import compute_psnr, compute_ssim_simple
from app.models.face_models import FaceModel

WORKING_MAX_SIDE = 768  # 섭동을 계산할 "작업 해상도"의 최대 변 길이


@dataclass
class CombinedResult:
    protected_image: Image.Image          # 최종 보호된 전체 사진 (원본 해상도)
    face_cosine_before: dict               # 공격 전 각 모델의 코사인 유사도 (전부 1.0)
    face_cosine_after: dict                # 공격 후 각 모델의 코사인 유사도
    photoguard_used: bool                  # PhotoGuard(VAE)가 실제로 적용됐는지
    photoguard_latent_distance: Optional[float] = None
    psnr: float = 0.0
    ssim: float = 0.0
    loss_type: str = "cosine"              # 이번 공격에 실제로 쓰인 손실 함수 종류
    lpips_used: bool = False               # LPIPS 페널티가 실제로 적용됐는지
    lpips_distance: Optional[float] = None  # 최종 LPIPS 지각적 거리 (작을수록 화질 보존이 잘 된 것)
    snapshots: List[dict] = field(default_factory=list)  # [{"step": int, "image": PIL.Image, "face_cosine": {...}}, ...]
    warnings: List[str] = field(default_factory=list)


def _resize_keep_aspect(img: Image.Image, max_side: int) -> Image.Image:
    """긴 변 기준으로 max_side를 넘지 않게 비율을 유지하며 축소합니다 (확대는 하지 않음)."""
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale >= 1.0:
        return img.copy()
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)


def _pil_to_tensor_pm1(img: Image.Image) -> torch.Tensor:
    """PIL(RGB) -> (1,3,H,W), [-1,1] 텐서."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0  # [0,1]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor * 2.0 - 1.0


def _tensor_pm1_to_pil(tensor: torch.Tensor) -> Image.Image:
    """(1,3,H,W), [-1,1] 텐서 -> PIL(RGB)."""
    arr = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    arr = (arr + 1.0) / 2.0 * 255.0
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _try_load_lpips(device: str = "cpu"):
    """
    LowKey 논문의 "loss = feature distance - LPIPS" 중 LPIPS(지각적 유사도) 항을
    쓰고 싶을 때 불러옵니다. VAE와 같은 패턴으로 - 실패해도 None을 돌려줘서
    파이프라인이 안 죽고 "LPIPS 없이" 계속 진행하도록 합니다.
    """
    try:
        import lpips
    except ImportError:
        return None
    try:
        fn = lpips.LPIPS(net="alex").to(device)
        for p in fn.parameters():
            p.requires_grad_(False)
        return fn.eval()
    except Exception:  # noqa: BLE001
        return None


def craft_combined_protection(
    original_img: Image.Image,
    face_models: List[FaceModel],
    vae=None,  # None이면 PhotoGuard 단계를 건너뜀 (앙상블만 수행)
    mtcnn: Optional[MTCNN] = None,
    epsilon: float = 0.04,
    steps: int = 30,
    face_weight: float = 1.0,
    vae_weight: float = 1.0,
    use_smoothing: bool = True,
    target_cosine: Optional[float] = 0.5,
    loss_type: str = "cosine",
    use_lpips: bool = False,
    lpips_weight: float = 5.0,
    snapshot_steps: Optional[List[int]] = None,
    attack_type: str = "pgd",  # Phase 6: "pgd" 또는 "cw"
    c_constant: float = 100.0,  # C&W 상수
    lr_cw: float = 0.01,  # C&W 학습률
) -> CombinedResult:
    """
    target_cosine: 각 모델의 코사인 유사도가 전부 이 값 이하로 떨어지면 steps를
    다 채우지 않고 조기 종료합니다 (기본 0.5). None으로 주면 steps를 끝까지 채웁니다.

    loss_type: "cosine"(기본) 또는 "l2"(LowKey 논문 방식 - 특징 공간 L2 거리).

    use_lpips / lpips_weight: True로 켜면 LowKey의 LPIPS 지각적 페널티를 추가합니다.

    snapshot_steps: 예) [5, 10, 15, 20, 25, 30] - 이 스텝들에 도달했을 때마다
    "그 시점까지 섭동이 적용된 사진"을 따로 저장해둡니다 (최종 결과와 별개로
    CombinedResult.snapshots에 담겨 나갑니다). target_cosine 조기종료가 그
    전에 걸리면, 그 이후 스텝은 저장되지 않습니다 - 전체 단계를 다 보고
    싶으면 target_cosine을 None(또는 음수)으로 꺼서 steps를 끝까지 채우세요.
    """
    warnings: List[str] = []
    if loss_type == "cosine":
        loss_fn = ensemble_cosine_loss
    elif loss_type == "l2":
        loss_fn = ensemble_feature_distance_loss
    elif loss_type == "angular":
        loss_fn = ensemble_angular_loss
    else:
        loss_fn = ensemble_cosine_loss  # 기본값
    snapshot_steps_set = set(snapshot_steps) if snapshot_steps else set()
    snapshots: List[dict] = []

    lpips_fn = _try_load_lpips() if use_lpips else None
    if use_lpips and lpips_fn is None:
        warnings.append("LPIPS 패키지/가중치를 불러오지 못해 LPIPS 페널티 없이 진행했습니다 ('pip install lpips'로 설치해보세요).")

    if mtcnn is None:
        mtcnn = MTCNN(image_size=160, margin=20, post_process=True)

    # --- 1) 작업 해상도로 축소 (원본이 너무 크면 CPU에서 느려서) ---
    working_img = _resize_keep_aspect(original_img, WORKING_MAX_SIDE)
    working_tensor = _pil_to_tensor_pm1(working_img)

    # --- 2) 얼굴 위치 찾기 (작업 해상도 기준, 한 번만) ---
    crop_box, prob = crop_face_with_box(working_img, mtcnn)
    x1, y1, x2, y2 = crop_box

    # --- 3) 섭동(delta) 준비 ---
    delta = torch.zeros_like(working_tensor, requires_grad=True)

    # Phase 5/6/7: 공격 방식 선택
    if attack_type == "pgd":
        # Phase 5: PGD 공격 (step_size 증가 + 모멘텀)
        step_size = max(epsilon / 6, 0.005)
        momentum = 0.9
        momentum_buffer = torch.zeros_like(working_tensor)
        use_pgd = True
        use_cw = False
        use_whitebox = False
    elif attack_type == "cw":
        # Phase 6: C&W 공격 (강화 L-BFGS 변형)
        momentum = 0.99
        momentum_buffer = torch.zeros_like(working_tensor)
        use_pgd = False
        use_cw = True
        use_whitebox = False
        print(f"  [C&W Enhanced] c_constant={c_constant}, lr={lr_cw}, momentum=0.99")
    elif attack_type == "whitebox-angular":
        # Phase 7: White-box Angular Attack (ArcFace 전용)
        step_size = max(epsilon / 4, 0.01)  # 더 큰 step_size
        momentum = 0.95  # 높은 모멘텀
        momentum_buffer = torch.zeros_like(working_tensor)
        use_pgd = False
        use_cw = False
        use_whitebox = True
        print(f"  [White-box Angular] Embedding 공간 직접 공략, epsilon={epsilon}, step_size={step_size:.4f}")
    else:
        use_pgd = True
        use_cw = False
        use_whitebox = False
        step_size = max(epsilon / 6, 0.005)
        momentum = 0.9
        momentum_buffer = torch.zeros_like(working_tensor)

    gaussian_kernel = make_gaussian_kernel(window=7, sigma=3.0) if use_smoothing else None

    # --- 4) 원본 기준값들 미리 계산 (공격 전 상태) ---
    with torch.no_grad():
        clean_face = F.interpolate(
            working_tensor[:, :, y1:y2, x1:x2], size=(160, 160), mode="bilinear", align_corners=False
        )
        original_embeddings = compute_original_embeddings(clean_face, face_models)
        face_cosine_before = {fm.name: 1.0 for fm in face_models}  # 자기 자신과의 유사도는 정의상 1.0

        original_latent_mean = None
        if vae is not None:
            vae_input_clean = F.interpolate(working_tensor, size=(VAE_WORKING_SIZE, VAE_WORKING_SIZE), mode="bilinear", align_corners=False)
            original_latent_mean = encode_latent_mean(vae, vae_input_clean)

    if vae is None:
        warnings.append("PhotoGuard(VAE)를 불러오지 못해 앙상블 얼굴 인식 공격만 적용했습니다.")

    # --- 5) 결합 최적화 루프 ---
    print_every = 1 if vae is not None else 10
    for step in range(steps):
        step_t0 = time.time()
        adv = torch.clamp(working_tensor + delta, -1.0, 1.0)

        # ① 얼굴 인식 앙상블 손실 (미분 가능한 슬라이싱 + 리사이즈)
        face_region = adv[:, :, y1:y2, x1:x2]
        face_160 = F.interpolate(face_region, size=(160, 160), mode="bilinear", align_corners=False)
        loss_face, per_model_cos = loss_fn(face_160, original_embeddings, face_models, gaussian_kernel)

        total_loss = face_weight * loss_face

        # ② PhotoGuard 손실 (VAE가 로드됐을 때만)
        if vae is not None:
            vae_input = F.interpolate(adv, size=(VAE_WORKING_SIZE, VAE_WORKING_SIZE), mode="bilinear", align_corners=False)
            latent = vae.encode(vae_input).latent_dist.mean
            vae_distance = F.mse_loss(latent, original_latent_mean)
            loss_vae = -vae_distance  # 거리를 최대화 = loss는 최소화
            total_loss = total_loss + vae_weight * loss_vae

        # ③ LPIPS 지각적 유사도 페널티 (켜져 있을 때만)
        if lpips_fn is not None:
            lpips_dist = lpips_fn(working_tensor, adv).squeeze()
            total_loss = total_loss + lpips_weight * lpips_dist

        for fm in face_models:
            fm.model.zero_grad(set_to_none=True)
        if vae is not None:
            vae.zero_grad(set_to_none=True)
        if lpips_fn is not None:
            lpips_fn.zero_grad(set_to_none=True)
        if delta.grad is not None:
            delta.grad.zero_()
        total_loss.backward()

        with torch.no_grad():
            grad = delta.grad.detach()

            if use_pgd:
                # Phase 5: PGD 모멘텀 적용
                momentum_buffer = momentum * momentum_buffer + grad.sign()
                delta -= step_size * momentum_buffer
            elif use_cw:
                # Phase 6: C&W 공격 (강화 버전)
                # L2 정규화 + 정규화된 gradient 사용
                grad_norm = torch.norm(grad) + 1e-8
                grad_normalized = grad / grad_norm

                # L2 페널티 항
                l2_term = (2.0 / c_constant) * delta

                # 결합된 그래디언트
                grad_combined = grad_normalized + l2_term

                # 모멘텀과 큰 학습률 사용
                momentum_buffer = momentum * momentum_buffer + grad_combined
                delta -= (lr_cw * 0.5) * momentum_buffer

            elif use_whitebox:
                # Phase 7: White-box Angular Attack
                # Embedding 공간의 각도를 최대화하기 위해 큰 step size 사용
                momentum_buffer = momentum * momentum_buffer + grad.sign()
                delta -= step_size * momentum_buffer

            delta.clamp_(-epsilon, epsilon)
        delta.requires_grad_(True)

        # 요청받은 스텝 번호에 도달했으면, 지금 시점의 사진을 따로 떠둡니다
        if (step + 1) in snapshot_steps_set:
            with torch.no_grad():
                snap_adv = torch.clamp(working_tensor + delta, -1.0, 1.0)
                snap_img = _tensor_pm1_to_pil(snap_adv).resize(original_img.size, Image.BILINEAR)
            snapshots.append({
                "step": step + 1,
                "image": snap_img,
                "face_cosine": dict(per_model_cos),
            })

        step_elapsed = time.time() - step_t0
        if (step + 1) % print_every == 0 or step == steps - 1:
            cos_str = ", ".join(f"{k}={v:.3f}" for k, v in per_model_cos.items())
            extra = ""
            if vae is not None:
                extra = f" | latent 거리: {vae_distance.item():.4f}"
            if lpips_fn is not None:
                extra += f" | LPIPS: {lpips_dist.item():.4f}"
            remaining = (steps - step - 1) * step_elapsed
            print(
                f"  [combined] step {step + 1:3d}/{steps} | {cos_str}{extra} "
                f"| {step_elapsed:.1f}초/스텝 (남은 시간 약 {remaining:.0f}초)"
            )

        # 목표 코사인 유사도 이하로 떨어졌으면 더 돌리지 않고 멈춥니다
        if target_cosine is not None and max(per_model_cos.values()) <= target_cosine:
            msg = (
                f"목표 코사인 유사도({target_cosine:.2f}) 이하로 떨어져 "
                f"{step + 1}/{steps} 스텝에서 조기 종료했습니다 (화질 저하를 줄이기 위함)."
            )
            print(f"  [combined] {msg}")
            warnings.append(msg)
            break

    # --- 6) 최종 결과 정리 ---
    with torch.no_grad():
        final_adv = torch.clamp(working_tensor + delta, -1.0, 1.0)
        final_face = F.interpolate(final_adv[:, :, y1:y2, x1:x2], size=(160, 160), mode="bilinear", align_corners=False)
        face_cosine_after = {}
        for fm, orig_emb in zip(face_models, original_embeddings):
            cur_emb = F.normalize(fm.model(final_face), dim=1)
            face_cosine_after[fm.name] = (orig_emb * cur_emb).sum(dim=1).item()

        photoguard_latent_distance = None
        if vae is not None:
            final_vae_input = F.interpolate(final_adv, size=(VAE_WORKING_SIZE, VAE_WORKING_SIZE), mode="bilinear", align_corners=False)
            final_latent = vae.encode(final_vae_input).latent_dist.mean
            photoguard_latent_distance = F.mse_loss(final_latent, original_latent_mean).item()

        final_lpips_distance = None
        if lpips_fn is not None:
            final_lpips_distance = lpips_fn(working_tensor, final_adv).squeeze().item()

    protected_working_img = _tensor_pm1_to_pil(final_adv)
    # 작업 해상도 -> 원본 해상도로 다시 확대 (원본 크기 그대로 최종 결과물 제공)
    protected_full_img = protected_working_img.resize(original_img.size, Image.BILINEAR)

    original_arr = np.array(original_img.convert("RGB"))
    protected_arr = np.array(protected_full_img)
    psnr = compute_psnr(original_arr, protected_arr)
    ssim = compute_ssim_simple(original_arr, protected_arr)

    return CombinedResult(
        protected_image=protected_full_img,
        face_cosine_before=face_cosine_before,
        face_cosine_after=face_cosine_after,
        photoguard_used=(vae is not None),
        photoguard_latent_distance=photoguard_latent_distance,
        psnr=psnr,
        ssim=ssim,
        loss_type=loss_type,
        lpips_used=(lpips_fn is not None),
        lpips_distance=final_lpips_distance,
        snapshots=snapshots,
        warnings=warnings,
    )
