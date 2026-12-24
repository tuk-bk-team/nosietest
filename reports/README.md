# 📚 적대적 섭동을 이용한 얼굴인식 회피 시스템 - 연구 보고서

> 2026년 11월 | DeepFake 방지 기술 연구팀

## 📋 문서 구성

### 1. 🎓 **최종 보고서** (필독)
**파일:** `deepfake_protection_final_report.html`

- **형식:** 전문적 HTML 문서 (브라우저에서 열기)
- **내용:**
  - 프로젝트 개요 및 연구 목표
  - 3개 얼굴 인식 모델 상세 분석
  - 3단계 공격 전략 (Phase 1, 2, 3)
  - 실험 결과 및 수치 분석
  - 기술 배경 및 성과
  - 향후 연구 방향

**🎯 추천:** 프로젝트 전체를 이해하려면 이 문서부터 시작하세요.

---

### 2. 🔍 **VGG-Face 모델 분석**
**파일:** `deepface_vggface_analysis.md`

- **형식:** Markdown 문서
- **내용:**
  - VGG-Face 모델의 상세 스펙
  - 우리 공격이 성공한 이유
  - 실제 응용 사례 (학술, 산업)
  - 최신성 평가
  - 다른 모델과의 비교

**🎯 추천:** VGG-Face의 약점을 이해하려면 이 문서를 읽으세요.

---

### 3. 🚀 **ArcFace 공략 전략**
**파일:** `arcface_attack_strategy.md`

- **형식:** Markdown 문서 (6가지 전략 제시)
- **내용:**
  - ArcFace의 강점 분석
  - ArcFace 공략 6가지 전략
    1. Epsilon 증가 (가장 쉬움)
    2. Angular Loss 사용
    3. 다중 모델 앙상블
    4. 적응적 공격 (화이트박스)
    5. C&W 공격
    6. 전이 공격
  - 각 전략의 구현 방법
  - 추천 로드맵

**🎯 추천:** ArcFace를 공략하는 방법을 찾고 있다면 이 문서를 참고하세요.

---

### 4. 🎬 **연구 결과 프레젠테이션**
**파일:** `deepfake_test_presentation.html`

- **형식:** 11-slide HTML 프레젠테이션
- **내용:**
  - Title Slide
  - 실험 목표
  - 이전 테스트 결과
  - 파라미터 최적화
  - 오늘 테스트 개요
  - FaceNet 상세 결과
  - DeepFace 상세 결과
  - 모델 성공률 비교
  - 분석 & 해석
  - 최종 결론
  - Thank You Slide

**🎯 추천:** 빠르게 결과를 파악하려면 이 슬라이드를 봅시다.

---

## 🎯 읽는 순서 추천

### **빠른 파악 (15분)**
1. 이 README 읽기
2. `deepfake_test_presentation.html` 슬라이드 보기

### **기본 이해 (30분)**
1. `deepfake_protection_final_report.html` - 섹션 1~4 (개요 + 기술배경 + 방법론 + 결과)

### **완벽한 이해 (1시간)**
1. `deepfake_protection_final_report.html` - 전체 읽기
2. `deepface_vggface_analysis.md` - VGG-Face 이해
3. `arcface_attack_strategy.md` - 향후 전략 검토

### **심화 학습 (2시간+)**
1. 모든 문서 정독
2. 각 모델의 논문 검토 (참고문헌 참조)
3. 코드 분석 (`backend/app/attacks/`)

---

## 📊 핵심 결과 요약

### ✅ 성공한 것
```
FaceNet (Inception-ResNet-V1)
- epsilon=0.40, steps=200으로 완벽 공략
- 코사인 유사도: 1.0 → -0.98
- 성공률: 100%
```

### ❌ 실패한 것
```
ArcFace (ResNet50)
- epsilon=0.40, steps=200에서도 공략 불가
- 거리: 0.0408 (매우 가까움)
- 원인: Angular Margin Loss의 강력함
```

---

## 🔗 관련 파일 위치

```
/Users/wook/Desktop/deepfake/
├── reports/                              ← 🎓 이 폴더
│   ├── README.md                         (이 파일)
│   ├── deepfake_protection_final_report.html
│   ├── deepface_vggface_analysis.md
│   ├── arcface_attack_strategy.md
│   └── deepfake_test_presentation.html
├── backend/                              ← 백엔드 코드
│   └── app/attacks/
│       ├── recognition_ensemble.py
│       └── combined.py
├── test_results/                         ← 테스트 결과 JSON/CSV
│   ├── phase1_result_*.json
│   ├── phase2_result_*.json
│   └── phase3_result_*.json
└── 보호사진/                             ← 보호된 이미지
    └── 02/
        ├── protected_final.png
        └── snapshot_step_*.png
```

---

## 📖 각 문서 열기

### HTML 파일 (브라우저에서 보기)
```bash
# 최종 보고서
open deepfake_protection_final_report.html

# 프레젠테이션
open deepfake_test_presentation.html
```

### Markdown 파일 (텍스트 에디터)
```bash
# VGG-Face 분석
open deepface_vggface_analysis.md

# ArcFace 공략 전략
open arcface_attack_strategy.md
```

---

## 🎓 기술 요약

| 항목 | 내용 |
|------|------|
| **연구 목표** | 적대적 섭동으로 얼굴 인식 시스템 회피 |
| **공격 대상** | FaceNet, VGG-Face, ArcFace |
| **성공 사례** | FaceNet 100% 공략 |
| **실패 사례** | ArcFace 견고함 (공략 불가) |
| **핵심 기술** | Angular Loss, Cosine Loss, 앙상블 공격 |
| **진행 기간** | Phase 1, 2, 3 (3주) |

---

## 💡 주요 발견

### 1. 모델 설계의 중요성
- **Angular Margin Loss:** ArcFace의 강점
- **Triplet Loss:** FaceNet의 상대적 약점

### 2. 아키텍처의 영향
- **ResNet50 (ArcFace):** 견고
- **Inception-ResNet (FaceNet):** 취약
- **VGG16 (VGG-Face):** 매우 취약 (하지만 불안정)

### 3. 산업 표준의 근거
- ArcFace가 산업 표준인 이유를 증명
- 레거시 시스템의 위험성 입증

---

## 🔮 향후 연구 방향

1. **C&W 공격:** ArcFace 도전
2. **화이트박스 공격:** 모델 내부 구조 활용
3. **Vision Transformer:** 최신 모델 공격
4. **물리적 공격:** Adversarial patches
5. **방어 메커니즘:** 견고한 모델 개발

---

## 📞 문의

본 연구는 순수 학술 목적으로 진행되었습니다.

**연구팀:** DeepFake 방지 기술 연구팀
**작성일:** 2026년 11월 9일

---

## ⚖️ 라이센스 및 주의사항

이 연구 자료는 **교육 및 학술 목적**으로 공개됩니다.

⚠️ **주의:**
- 비인가 시스템 공격에 사용 금지
- 개인의 사생활 침해에 사용 금지
- 법적 책임은 사용자에게 있습니다

---

**Happy Research! 🚀**
