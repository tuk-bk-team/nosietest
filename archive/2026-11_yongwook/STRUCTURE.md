# 📁 DeepFake 방지 프로젝트 - 폴더 구조

> 적대적 섭동을 이용한 얼굴인식 회피 시스템 | 최종 정리 버전

---

## 🎯 프로젝트 개요

```
DeepFake 방지 기술 연구팀
└─ Phase 1, 2, 3 공격 실험
   └─ FaceNet 완벽 공략 성공! ✅
```

---

## 📂 폴더 구조

```
/deepfake/
│
├── 📚 reports/                    ⭐ 최종 보고서들 (필독!)
│   ├── deepfake_protection_final_report.html
│   ├── deepfake_test_presentation.html
│   ├── deepface_vggface_analysis.md
│   ├── arcface_attack_strategy.md
│   └── README.md
│
├── 🔧 backend/                    ⚙️ 핵심 백엔드 서버
│   ├── app/
│   │   ├── main.py              (FastAPI 메인 서버)
│   │   ├── attacks/
│   │   │   ├── recognition_ensemble.py  (앙상블 공격 로직)
│   │   │   ├── combined.py      (LowKey + PhotoGuard)
│   │   │   └── generation_photoguard.py (VAE 기반 공격)
│   │   ├── models/
│   │   │   └── face_models.py   (모델 로더)
│   │   ├── face_detect.py       (얼굴 감지)
│   │   ├── metrics.py           (PSNR, SSIM 계산)
│   │   └── results_log.py       (결과 로깅)
│   ├── venv/                    (Python 가상 환경)
│   ├── requirements.txt          (의존성)
│   └── scripts/                 (유틸리티 스크립트)
│
├── 🖌️ frontend/                   🎨 프론트엔드 (Next.js)
│   ├── app/
│   │   ├── page.tsx            (메인 페이지)
│   │   ├── full-protect/        (전체 보호 페이지)
│   │   ├── epsilon-sweep/       (파라미터 최적화)
│   │   └── ...
│   └── lib/
│       └── charts.tsx           (차트 컴포넌트)
│
├── 🖼️ 보호사진/                   📸 테스트 결과 이미지
│   ├── original.jpg            (원본 이미지)
│   ├── 01/                      Phase 1 (ε=0.20, steps=40)
│   │   └── protected_*.png
│   ├── 02/                      Phase 2 (ε=0.30, steps=100) - 비어있음
│   ├── 03/                      Phase 3 (ε=0.40, steps=200) ✅
│   │   └── protected_final.png
│   └── README.md
│
├── 📊 test_results/              📈 테스트 결과 데이터 (JSON/CSV)
│   ├── phase1_result_*.json
│   ├── phase2_result_*.json
│   ├── phase3_result_*.json
│   └── comparison_*.csv
│
├── 📝 scripts/                    🧪 테스트 스크립트 (실행 가능)
│   ├── phase1_full_test.py      (Phase 1 테스트)
│   ├── phase2_full_test.py      (Phase 2 테스트)
│   └── phase3_full_test.py      (Phase 3 테스트)
│
├── 📦 archive/                    🗂️ 과거 실험 파일 (참고용)
│   ├── batch_*.py               (초기 실험 스크립트)
│   ├── verify_*.py              (검증 스크립트)
│   ├── *.html                   (오래된 프레젠테이션)
│   └── *.png, *.jpeg            (테스트 이미지)
│
├── .git/                         💾 Git 저장소
├── .gitignore                    📝 Git 무시 규칙
└── STRUCTURE.md                  (이 파일)
```

---

## 🎯 각 폴더 상세 설명

### 📚 **reports/** - 최종 보고서 (⭐ 필독!)

| 파일 | 설명 | 용도 |
|------|------|------|
| `deepfake_protection_final_report.html` | 전문 최종 보고서 (44K) | 완벽한 이해 |
| `deepfake_test_presentation.html` | 11-slide 슬라이드 (23K) | 빠른 파악 |
| `deepface_vggface_analysis.md` | VGG-Face 분석 (12K) | 약점 이해 |
| `arcface_attack_strategy.md` | ArcFace 공략 전략 (16K) | 향후 연구 |
| `README.md` | 문서 가이드 (6K) | 읽는 순서 |

**🎯 추천:** 먼저 `reports/README.md`를 읽고, 다음으로 `deepfake_protection_final_report.html`을 엽니다.

---

### 🔧 **backend/** - 핵심 서버 코드

```
실행 방법:
cd backend
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**주요 파일:**
- `app/main.py`: FastAPI 메인 서버 (GET /health, POST /protect, POST /verify)
- `app/attacks/recognition_ensemble.py`: 앙상블 공격 (손실 함수 포함)
- `app/attacks/combined.py`: LowKey + PhotoGuard 결합 파이프라인
- `app/models/face_models.py`: FaceNet 모델 로더

**엔드포인트:**
- `GET /health`: 서버 상태 확인
- `POST /protect`: 이미지 보호 처리 (epsilon, steps 등 파라미터)
- `POST /verify`: 두 이미지 비교 (FaceNet + DeepFace)

---

### 🖌️ **frontend/** - Next.js 프론트엔드

```
실행 방법:
cd frontend
npm install
npm run dev
# http://localhost:3000에서 접속
```

**주요 페이지:**
- `/`: 메인 보호 페이지
- `/full-protect`: 전체 보호 기능
- `/epsilon-sweep`: 파라미터 최적화 실험

---

### 🖼️ **보호사진/** - 테스트 결과 이미지

| 폴더 | Phase | 파라미터 | 상태 | 결과 |
|------|-------|---------|------|------|
| `01/` | Phase 1 | ε=0.20, steps=40 | 7개 이미지 | VGG-Face 부분 성공 |
| `02/` | Phase 2 | ε=0.30, steps=100 | 비어있음 | 실패 |
| `03/` | Phase 3 | ε=0.40, steps=200 | protected_final.png | **FaceNet 100% 성공!** ✅ |

**Phase 3 성공 이미지:**
- 파일: `보호사진/03/protected_final.png`
- FaceNet 코사인 유사도: 1.0 → -0.98 (완벽한 회피!)

---

### 📊 **test_results/** - 테스트 결과 데이터

각 Phase 테스트의 결과를 JSON/CSV로 저장:

```
phase1_result_20261109_153621.json
├─ epsilon: 0.20
├─ steps: 40
├─ results: [...]
└─ arcface_success_rate: "0%"

phase3_result_20261109_154236.json
├─ epsilon: 0.40
├─ steps: 200
├─ results: [...]
└─ arcface_success_rate: "0%"
```

**용도:** 실험 데이터 추적, 통계 분석

---

### 📝 **scripts/** - 테스트 스크립트

실행 가능한 Python 스크립트들:

```bash
# Phase 1 테스트
python scripts/phase1_full_test.py

# Phase 2 테스트
python scripts/phase2_full_test.py

# Phase 3 테스트 (성공!)
python scripts/phase3_full_test.py
```

**각 스크립트의 기능:**
1. 원본 이미지 보호 처리
2. 스냅샷 저장 (진행 과정)
3. FaceNet + DeepFace 검증
4. 결과 분석 및 저장

---

### 📦 **archive/** - 과거 실험 파일

**포함 내용:**
- 초기 batch 테스트 스크립트 (`batch_*.py`)
- 검증 스크립트 (`verify_*.py`)
- 오래된 프레젠테이션 HTML
- 실험용 이미지 파일

**목적:** 과거 실험 과정 기록 (참고용)

---

## 🚀 빠른 시작 가이드

### 1️⃣ **보고서 읽기** (15분)
```bash
open reports/README.md              # 가이드 읽기
open reports/deepfake_protection_final_report.html  # 최종 보고서
```

### 2️⃣ **백엔드 실행** (필요시)
```bash
cd backend
source venv/bin/activate
uvicorn app.main:app --reload --port 8000
```

### 3️⃣ **테스트 재현** (필요시)
```bash
python scripts/phase3_full_test.py  # Phase 3 테스트 재현
```

### 4️⃣ **결과 확인**
```bash
# Phase 3 성공 이미지
open 보호사진/03/protected_final.png

# 테스트 결과 데이터
cat test_results/phase3_result_*.json
```

---

## 📊 핵심 결과 요약

### ✅ 성공 (FaceNet)
```
보호사진/03/protected_final.png
- 코사인 유사도: 1.0 → -0.98
- 성공률: 100%
- 처리시간: 13.4초
```

### ❌ 실패 (ArcFace)
```
모든 Phase에서 공략 실패
- Phase 1: 거리 0.0209
- Phase 2: 거리 0.0219
- Phase 3: 거리 0.0408
→ ArcFace의 Angular Margin Loss 너무 강함
```

---

## 💡 파일 정리 규칙

| 파일 유형 | 위치 | 설명 |
|-----------|------|------|
| 최종 보고서 | `reports/` | HTML, Markdown 문서 |
| 핵심 코드 | `backend/` | FastAPI 서버 |
| 테스트 스크립트 | `scripts/` | 실행 가능한 Python 파일 |
| 테스트 결과 | `test_results/` | JSON/CSV 데이터 |
| 보호 이미지 | `보호사진/` | PNG 이미지 |
| 과거 파일 | `archive/` | 참고용 실험 파일 |

---

## 🎯 폴더 정리 완료!

**정리 내용:**
- ✅ 실험용 파일들 → archive/ 이동
- ✅ 테스트 스크립트 → scripts/ 이동
- ✅ 불필요한 파일 삭제 (noiseimage, verify_venv 등)
- ✅ 시스템 파일 삭제 (.DS_Store)
- ✅ 폴더 구조 명확화

**최종 상태:** 깔끔하고 체계적인 구조 ✨

---

## 📞 문의

**연구팀:** DeepFake 방지 기술 연구팀  
**작성일:** 2026년 11월 9일

---

**Happy Research! 🚀**
