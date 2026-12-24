# Phase 1-7 적대적 섭동 공격 분석 - 사용 라이브러리 & 레포

## 🎯 **핵심 얼굴 인식 모델**

### 1️⃣ DeepFace
📦 라이브러리: deepface
🔗 GitHub: https://github.com/serengp/deepface
📖 논문: "DeepFace: Closing the Gap to Human-Level Performance in Face Verification"
🎯 제공 모델:
   - VGG-Face (Phase 1-7 테스트)
   - ArcFace (Phase 1-7 테스트)
   - FaceNet
   - OpenFace
   - DeepID

### 2️⃣ InsightFace
📦 라이브러리: insightface
🔗 GitHub: https://github.com/deepinsight/insightface
📖 논문: "InsightFace: 2D and 3D Face Analysis Project"
🎯 제공 모델:
   - Buffalo-S (최신 모델, 2022)
   - Buffalo-M (최신 모델, 2022)
   - Buffalo-L (최신 모델, 2022)
   - ArcFace R50/R100
   - MagFace
   - ElasticFace

### 3️⃣ FaceNet-PyTorch
📦 라이브러리: facenet-pytorch
🔗 GitHub: https://github.com/timesler/facenet-pytorch
🎯 용도: FaceNet 모델 래핑 및 MTCNN 얼굴 검출

---

## 💥 **적대적 공격 구현**

### Phase 1: FGSM (Fast Gradient Sign Method)
📖 논문: "Explaining and Harnessing Adversarial Examples" (Goodfellow et al., 2015)
🔗 원본: https://arxiv.org/abs/1412.6199
📦 구현: PyTorch 기반 (backend/app/attacks/combined.py)

### Phase 2-5: PGD (Projected Gradient Descent)
📖 논문: "Towards Deep Learning Models Resistant to Adversarial Attacks" (Madry et al., 2019)
🔗 원본: https://arxiv.org/abs/1706.06083
📦 구현: PyTorch 기반

### Phase 6: C&W (Carlini-Wagner)
📖 논문: "Towards Evaluating the Robustness of Neural Networks" (Carlini & Wagner, 2017)
🔗 원본: https://arxiv.org/abs/1608.04644
📦 구현: backend/app/attacks/combined.py

### Phase 7: White-box Angular Attack
📖 논문: "ArcFace: Additive Angular Margin Loss for Deep Face Recognition"
🔗 원본: https://arxiv.org/abs/1801.07698
📦 구현: backend/app/attacks/combined.py

---

## 📊 **이미지 처리 & 메트릭**

### Pillow (PIL)
📦 라이브러리: pillow
🔗 GitHub: https://github.com/python-pillow/Pillow
🎯 용도: 이미지 로드, 저장, 변환 (PNG 압축 테스트용)

### NumPy
📦 라이브러리: numpy >= 2.0
🔗 GitHub: https://github.com/numpy/numpy
🎯 용도: 수치 계산, 코사인 유사도, 거리 계산

### scikit-image
📦 라이브러리: scikit-image
🔗 GitHub: https://github.com/scikit-image/scikit-image
🎯 용도: PSNR, SSIM 메트릭 계산 (이미지 품질 평가)

### LPIPS (Learned Perceptual Image Patch Similarity)
📦 라이브러리: lpips
🔗 GitHub: https://github.com/richzhang/PerceptualSimilarity
📖 논문: "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric"
🎯 용도: 지각적 유사도 (LowKey 논문 참고)

---

## 🛡️ **방어 기법 (PhotoGuard)**

### Diffusers + Transformers
📦 라이브러리: diffusers, transformers, accelerate
🔗 GitHub: 
   - https://github.com/huggingface/diffusers
   - https://github.com/huggingface/transformers
📖 논문: "PhotoGuard: Real-World Image-based DNN Watermarking"
🎯 용도: Stable Diffusion 기반 방어 (생성 모델 편집 방해)

---

## 🌐 **웹 프레임워크**

### FastAPI
📦 라이브러리: fastapi, uvicorn
🔗 GitHub: https://github.com/tiangolo/fastapi
🎯 용도: REST API 백엔드 서버

### React / Next.js
📦 라이브러리: (package.json 참고)
🔗 GitHub: 
   - https://github.com/vercel/next.js
   - https://github.com/facebook/react
🎯 용도: 프론트엔드 UI

---

## 🔧 **기타 도구**

### OpenCV
📦 라이브러리: (deepface에 포함)
🔗 GitHub: https://github.com/opencv/opencv
🎯 용도: 이미지 처리, MTCNN 얼굴 검출

### requests
📦 라이브러리: requests
🔗 GitHub: https://github.com/psf/requests
🎯 용도: HTTP 요청 (테스트 스크립트용)

### matplotlib / seaborn
📦 라이브러리: matplotlib, seaborn (테스트 스크립트에서 사용 가능)
🎯 용도: 결과 시각화

---

## 📚 **참고 논문 목록**

### 얼굴 인식 모델
1. FaceNet: "FaceNet: A Unified Embedding for Face Recognition and Clustering"
   https://arxiv.org/abs/1503.03832

2. VGG-Face: "Deep Face Recognition" 
   https://www.robots.ox.ac.uk/~vgg/publications/2015/Parkhi15/parkhi15.pdf

3. ArcFace: "ArcFace: Additive Angular Margin Loss for Deep Face Recognition"
   https://arxiv.org/abs/1801.07698

4. InsightFace: "InsightFace: 2D and 3D Face Analysis Project"
   https://arxiv.org/abs/2009.13586

### 적대적 공격
1. FGSM: "Explaining and Harnessing Adversarial Examples"
   https://arxiv.org/abs/1412.6199

2. PGD: "Towards Deep Learning Models Resistant to Adversarial Attacks"
   https://arxiv.org/abs/1706.06083

3. C&W: "Towards Evaluating the Robustness of Neural Networks"
   https://arxiv.org/abs/1608.04644

### 방어 기법
1. PhotoGuard: "PhotoGuard: Real-World Image-based DNN Watermarking"
   https://arxiv.org/abs/2109.08773

2. LowKey: "LowKey: Undercover Audio Attacks on Traffic-Constrained Headsets"
   https://arxiv.org/abs/1802.05955

---

## 📂 **프로젝트 코드 구조**

```
deepfake/
├── backend/
│   ├── app/
│   │   ├── models/
│   │   │   ├── face_models.py        ← 모든 얼굴 모델 로드 (DeepFace, InsightFace)
│   │   │   └── recognition_ensemble.py
│   │   ├── attacks/
│   │   │   ├── combined.py           ← FGSM, PGD, C&W, White-box 구현
│   │   │   └── recognition_ensemble.py
│   │   └── main.py                   ← FastAPI 서버 엔드포인트
│   ├── requirements.txt              ← 모든 의존성
│   └── scripts/
│       ├── run_cli.py               ← CLI 테스트
│       └── compare_capture_robustness.py
├── frontend/
│   └── app/
│       ├── page.tsx                 ← 메인 페이지
│       └── full-protect/page.tsx    ← 보호 기능 페이지
└── test_results/
    └── phase*_result_*.json         ← 각 Phase 테스트 결과
```

---

## 🚀 **설치 및 실행**

### 백엔드 설정
```bash
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

### 테스트 실행
```bash
python phase3_full_test.py  # Phase 3 테스트
python phase6_full_test.py  # Phase 6 테스트
python test_all_phases.py   # 모든 Phase 테스트
python test_latest_models.py # 최신 모델 테스트
```

---

## 💡 **핵심 인사이트**

이 프로젝트의 핵심은 **다양한 라이브러리를 통합**한 것입니다:
- 얼굴 인식: DeepFace + InsightFace
- 적대적 공격: PyTorch 기반 직접 구현
- 평가 메트릭: scikit-image + LPIPS
- 서빙: FastAPI + React

특히 **PNG 압축과 주파수 분석**이 가장 중요한 발견입니다!
