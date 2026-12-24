"""
app/main.py
--------------------------------------------------------------------------
FastAPI 백엔드 서버. 프론트엔드(Next.js)에서 사진을 업로드하면, 이 서버가
"앙상블 LowKey 공격 + PhotoGuard 공격"을 결합해서 적용한 뒤 결과를 돌려줍니다.

실행 방법 (backend/ 폴더 기준):
  python3 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
  uvicorn app.main:app --reload --port 8000

그 다음 프론트엔드(frontend/)에서 http://localhost:8000 으로 요청을 보내면 됩니다.
(둘 다 로컬에서 돌리는 걸 기준으로, CORS는 localhost 전체를 허용해뒀습니다.)
"""

import base64
import io
import time
import traceback

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from PIL import Image

from facenet_pytorch import MTCNN

from app.attacks.combined import craft_combined_protection
from app.attacks.recognition_ensemble import compute_original_embeddings
from app.face_detect import crop_face_with_box, extract_face_tensor
from app.models.face_models import load_face_ensemble
from app import results_log

app = FastAPI(title="딥페이크 방지 이미지 변환 서비스 API")

# 로컬 개발 단계라 모든 localhost 출처를 허용합니다.
# (배포할 때는 실제 프론트엔드 도메인만 넣는 식으로 좁혀야 합니다.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------
# 모델은 서버가 켜질 때 "딱 한 번만" 불러옵니다 (요청마다 다시 불러오면 매우 느림).
# --------------------------------------------------------------------
print("=" * 60)
print("서버 시작: 얼굴 인식 앙상블 모델 불러오는 중...")
FACE_MODELS = load_face_ensemble(device="cpu")
print(f"얼굴 인식 모델 {len(FACE_MODELS)}개 준비 완료: {[m.name for m in FACE_MODELS]}")

VAE = None
VAE_LOAD_ERROR = None
try:
    from app.attacks.generation_photoguard import load_vae
    print("PhotoGuard용 VAE 불러오는 중 (HuggingFace 다운로드, 처음엔 시간이 걸릴 수 있습니다)...")
    VAE = load_vae(device="cpu")
    print("VAE 준비 완료 - PhotoGuard 공격도 같이 적용됩니다.")
except Exception as e:  # noqa: BLE001
    VAE_LOAD_ERROR = str(e)
    print(f"[경고] VAE를 불러오지 못했습니다 - PhotoGuard 없이 앙상블 공격만 제공합니다.\n사유: {e}")
print("=" * 60)

# --------------------------------------------------------------------
# /verify 전용 얼굴 검출기와, 엡실론 스윕 테스트 결과를 쌓아둘 DB를 준비합니다.
# (combined.py 안에서 쓰는 MTCNN 설정과 동일하게 맞췄습니다: image_size=160, margin=20)
# --------------------------------------------------------------------
VERIFY_MTCNN = MTCNN(image_size=160, margin=20, post_process=True)
results_log.init_db()
print(f"테스트 기록 DB 준비 완료: {results_log.DB_PATH}")
print("=" * 60)


@app.get("/health")
def health():
    """서버/모델 상태 확인용. 프론트엔드가 시작할 때 이걸 먼저 찔러보면 됩니다."""
    return {
        "status": "ok",
        "face_models": [m.name for m in FACE_MODELS],
        "photoguard_available": VAE is not None,
        "photoguard_error": VAE_LOAD_ERROR,
    }


@app.post("/protect")
async def protect(
    file: UploadFile = File(...),
    epsilon: float = Form(0.40),  # Phase 4/5/6: 3개 모델 동시 공격
    steps: int = Form(200),  # Phase 4/5/6: 많은 최적화 스텝
    use_photoguard: bool = Form(False),  # 최적화: 기본값 비활성화 (VAE 계산 생략)
    target_cosine: float = Form(-1),  # Phase 4/5/6: 조기종료 없음 (음수 = 비활성화)
    loss_type: str = Form("cosine"),  # Phase 4/5/6: 코사인 손실
    use_lpips: bool = Form(False),
    lpips_weight: float = Form(5.0),
    use_smoothing: bool = Form(False),  # 최적화: 가우시안 스무딩 비활성화
    snapshot_steps: str = Form(""),
    attack_type: str = Form("pgd"),  # Phase 6: "pgd" 또는 "cw"
    c_constant: float = Form(100.0),  # Phase 6: C&W 상수
    lr_cw: float = Form(0.01),  # Phase 6: C&W 학습률
):
    """
    사진을 업로드 받아서 보호 처리된 사진을 돌려줍니다.

    요청(form-data):
      - file: 이미지 파일
      - epsilon: 섭동 크기 (기본 0.10)
      - steps: 최적화 스텝 수 (기본 20 - 빠른 응답)
      - use_photoguard: PhotoGuard 공격 활성화 (기본 False - 속도 최적화)
      - target_cosine: 목표 코사인 유사도 (기본 0.4 - 이 이하면 조기종료)
      - loss_type: "cosine" 또는 "l2" (기본 "cosine")
      - use_lpips: LPIPS 페널티 (기본 False)
      - use_smoothing: 가우시안 스무딩 (기본 False - 속도 최적화)
      - lpips_weight: LPIPS 가중치 (기본 5.0)
      - snapshot_steps: 스냅샷 스텝들 (예: "5,10,15,20")

    응답(JSON): { protected_image_base64, metrics: {...}, snapshots: [...], warnings: [...] }
    """
    t0 = time.time()
    try:
        raw = await file.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")

        vae_to_use = VAE if (use_photoguard and VAE is not None) else None
        target_cosine_arg = None if target_cosine < 0 else target_cosine

        # "5,10,15,20,25,30" 같은 문자열을 [5,10,15,20,25,30]으로 파싱 (빈 문자열이면 빈 리스트)
        snapshot_steps_parsed = [
            int(s.strip()) for s in snapshot_steps.split(",") if s.strip()
        ] if snapshot_steps else []

        result = craft_combined_protection(
            original_img=img,
            face_models=FACE_MODELS,
            vae=vae_to_use,
            epsilon=epsilon,
            steps=steps,
            target_cosine=target_cosine_arg,
            loss_type=loss_type,
            use_lpips=use_lpips,
            lpips_weight=lpips_weight,
            use_smoothing=use_smoothing,
            snapshot_steps=snapshot_steps_parsed,
            attack_type=attack_type,
            c_constant=c_constant,
            lr_cw=lr_cw,
        )

        buf = io.BytesIO()
        result.protected_image.save(buf, format="PNG")
        protected_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        # 단계별 스냅샷들도 전부 base64로 인코딩해서 같이 돌려줍니다.
        snapshots_out = []
        for snap in result.snapshots:
            snap_buf = io.BytesIO()
            snap["image"].save(snap_buf, format="PNG")
            snapshots_out.append({
                "step": snap["step"],
                "image_base64": base64.b64encode(snap_buf.getvalue()).decode("ascii"),
                "face_cosine": snap["face_cosine"],
            })

        elapsed = time.time() - t0
        return JSONResponse({
            "protected_image_base64": protected_b64,
            "metrics": {
                "face_cosine_before": result.face_cosine_before,
                "face_cosine_after": result.face_cosine_after,
                "photoguard_used": result.photoguard_used,
                "photoguard_latent_distance": result.photoguard_latent_distance,
                "psnr": result.psnr,
                "ssim": result.ssim,
                "loss_type": result.loss_type,
                "lpips_used": result.lpips_used,
                "lpips_distance": result.lpips_distance,
            },
            "snapshots": snapshots_out,
            "warnings": result.warnings,
            "elapsed_seconds": round(elapsed, 2),
        })
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


# ==========================================================================
# 엡실론 스윕 실험용 엔드포인트
# --------------------------------------------------------------------------
# 사용 흐름:
#   1) 프론트에서 /protect를 epsilon 값 여러 개로 반복 호출해서 사진을 여러 장 만듭니다.
#   2) 각 결과 사진마다 "테스트" 버튼을 누르면 /verify를 호출합니다.
#      -> 원본 사진 vs 그 결과 사진을 "새로" 다시 얼굴 검출 + 임베딩 비교해서
#         (생성할 때 쓴 값을 재사용하지 않고) 독립적으로 성공/실패를 판정합니다.
#         (파일을 한 번 PNG로 저장했다가 다시 올리는 과정 자체도 거치기 때문에,
#          "다운로드한 파일을 그대로 다시 썼을 때도 보호 효과가 유지되는지"까지
#          같이 확인하는 셈입니다.)
#   3) /verify 결과를 /log_test로 보내면 DB(backend/results/test_log.db)에 쌓입니다.
#   4) /test_history, /test_history/export.csv 로 쌓인 데이터를 확인/다운로드합니다.
# ==========================================================================


@app.post("/verify")
async def verify(
    original_file: UploadFile = File(...),
    candidate_file: UploadFile = File(...),
    threshold: float = Form(0.5),
    include_deepface: bool = Form(False),
):
    """
    두 장의 사진(원본 vs 테스트할 사진)을 받아서, 각 얼굴 인식 모델이
    "같은 사람"이라고 판단하는지를 새로 계산합니다.

    - FaceNet: 코사인 유사도 기반 (기본)
    - DeepFace: cosine distance 기반 (선택사항)

    요청(form-data):
      - original_file, candidate_file: 이미지 파일
      - threshold: 0.5 (FaceNet 기준)
      - include_deepface: true면 DeepFace도 함께 검증
    """
    try:
        original_raw = await original_file.read()
        candidate_raw = await candidate_file.read()
        original_img = Image.open(io.BytesIO(original_raw)).convert("RGB")
        candidate_img = Image.open(io.BytesIO(candidate_raw)).convert("RGB")

        warnings = []

        # === FaceNet 검증 ===
        def embed(img: Image.Image, label: str):
            try:
                crop_box, _prob = crop_face_with_box(img, VERIFY_MTCNN)
            except RuntimeError as e:
                raise RuntimeError(f"{label} 사진에서 얼굴을 찾지 못했습니다: {e}")
            face_tensor = extract_face_tensor(img, crop_box)
            return compute_original_embeddings(face_tensor, FACE_MODELS)

        original_embeddings = embed(original_img, "원본")
        candidate_embeddings = embed(candidate_img, "테스트")

        cosine = {}
        success_per_model = {}
        for fm, orig_emb, cand_emb in zip(FACE_MODELS, original_embeddings, candidate_embeddings):
            cos = (orig_emb * cand_emb).sum(dim=1).item()
            cosine[fm.name] = cos
            success_per_model[fm.name] = cos < threshold

        overall_success = all(success_per_model.values()) if success_per_model else False

        result = {
            "cosine": cosine,
            "success_per_model": success_per_model,
            "success": overall_success,
            "threshold": threshold,
            "warnings": warnings,
        }

        # === DeepFace 검증 (선택사항) ===
        if include_deepface:
            try:
                from deepface import DeepFace

                # 임시 파일로 저장
                original_path = "/tmp/verify_original.jpg"
                candidate_path = "/tmp/verify_candidate.jpg"
                original_img.save(original_path)
                candidate_img.save(candidate_path)

                deepface_results = {}
                for model_name in ["VGG-Face", "ArcFace", "FaceNet"]:
                    try:
                        verify_result = DeepFace.verify(
                            img1_path=original_path,
                            img2_path=candidate_path,
                            model_name=model_name,
                            enforce_detection=False,
                            distance_metric="cosine"
                        )
                        deepface_results[model_name] = {
                            "verified": verify_result["verified"],
                            "distance": float(verify_result["distance"]),
                            "threshold": float(verify_result["threshold"])
                        }
                    except Exception as e:
                        deepface_results[model_name] = {"error": str(e)}

                result["deepface"] = deepface_results
            except ImportError:
                warnings.append("DeepFace를 불러올 수 없습니다.")

        return JSONResponse(result)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/log_test")
async def log_test(
    source_name: str = Form(...),
    epsilon: float = Form(...),
    steps: int = Form(...),
    use_photoguard: bool = Form(...),
    threshold: float = Form(...),
    psnr: float = Form(...),
    ssim: float = Form(...),
    cosine_before: str = Form(...),  # JSON 문자열로 보내주세요: {"model":0.9,...}
    cosine_after: str = Form(...),
    success: bool = Form(...),
    note: str = Form(""),
):
    """
    테스트 결과 1건을 누적 데이터셋(backend/results/test_log.db)에 기록합니다.
    cosine_before/cosine_after는 JSON.stringify({...}) 형태의 문자열로 보내주세요.
    """
    try:
        import json as _json
        record = results_log.insert_test_record(
            source_name=source_name,
            epsilon=epsilon,
            steps=steps,
            use_photoguard=use_photoguard,
            threshold=threshold,
            psnr=psnr,
            ssim=ssim,
            cosine_before=_json.loads(cosine_before),
            cosine_after=_json.loads(cosine_after),
            success=success,
            note=note,
        )
        return JSONResponse(record)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/test_history")
def test_history():
    """지금까지 쌓인 엡실론 스윕 테스트 기록을 전부 돌려줍니다 (최신순)."""
    return JSONResponse({"records": results_log.get_all_records()})


@app.get("/test_history/export.csv")
def test_history_export_csv():
    """쌓인 기록 전체를 CSV 파일로 내려줍니다 (보고서/발표 자료용)."""
    csv_text = results_log.export_csv()
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sweep_test_history.csv"},
    )
