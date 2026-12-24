# Phase 8: 저주파 공격 최적화 실험

## 개요
Phase 6-7의 저주파 공격을 기반으로 최적 파라미터를 찾기 위한 실험 시리즈

## 실험 목표
- VGG-Face를 우회하면서 육안으로 노이즈가 보이지 않는 파라미터 찾기
- 고주파 공격(Phase 3-5)과 저주파 공격(Phase 6-7)의 차이 분석
- 최적 epsilon, steps, c_constant, lr 조합 결정

## 실험 구성

### Phase 8A: Epsilon 스윕 (0.5~1.2)
**파일:** `phase8_epsilon_sweep.py`
- **목표:** epsilon 값에 따른 성능 변화 측정
- **공격 방식:** C&W (고주파 특성)
- **설정:** epsilon 0.5~1.2, steps 300
- **결과:** 
  - FaceNet 우회 성공 (epsilon 0.5-0.7)
  - PSNR 24.37 dB (노이즈 보임)
  - VGG-Face는 우회 불가

### Phase 8B: 색공간 비교 (RGB vs YUV vs HSV)
**파일:** `phase8b_colorspace_test.py`
- **목표:** 색공간 변경이 공격 효율성에 미치는 영향 분석
- **공격 방식:** PGD (저주파)
- **설정:** epsilon 0.4, steps 200 (Phase 6,7과 동일)
- **결과:**
  - RGB: FaceNet 2/3 우회, VGG-Face 실패
  - YUV/HSV: 에러 발생 (형식 호환성 문제)

### Phase 8D: 파라미터 미세조정
**파일:** `phase8d_parameter_tuning.py`
- **목표:** VGG-Face 우회 가능한 최적 파라미터 찾기
- **공격 방식:** PGD (저주파)
- **설정:** epsilon 0.35~0.5, steps 200~300
- **결과:**
  - 최고 성능: epsilon 0.35, steps 250 (PSNR 26.85 dB)
  - VGG-Face 여전히 우회 불가

### Phase 9: 시각 비교 (육안 검증)
**파일:** `phase9_visual_comparison.py`
- **목표:** 사용자 육안으로 최적 파라미터 판단
- **공격 방식:** PGD (저주파)
- **설정:** epsilon 0.3~0.5, steps 150~250
- **결과:** 파일명에 파라미터 표시하여 직접 비교 가능

### Phase 6 정확 재현
**파일:** `phase_06_exact_recreation.py`
- **목표:** Phase 6의 정확한 설정 재현
- **공격 방식:** C&W
- **설정:** epsilon 0.6, steps 300, c_constant 5.0, lr 0.1
- **결과:**
  - VGG-Face 우회 성공
  - PSNR 44.64 dB (깔끔함) ← 목표 품질

## 핵심 발견

### 1. 고주파 vs 저주파 특성
- **High-Frequency (Phase 3-5, 8A):**
  - FaceNet 우회 ✓
  - PSNR 낮음 (24-27 dB)
  - 육안으로 노이즈 보임

- **Low-Frequency (Phase 6-7):**
  - VGG-Face 우회 ✓
  - PSNR 높음 (44.64 dB)
  - 육안으로 거의 안 보임

### 2. 파라미터 효과
- **epsilon:** 클수록 공격 강함, PSNR 낮음
- **steps:** 많을수록 공격 강함, 수렴 가능
- **c_constant:** 작을수록 빠른 수렴, 5.0이 최적
- **lr:** 학습률, 0.1이 적절

### 3. 미해결 과제
- VGG-Face를 우회하면서 깔끔한 파라미터 조합 찾기
- 모든 모델(FaceNet, VGG-Face, ArcFace) 동시 우회 불가능
- 색공간 변경의 실질적 효과 제한적

## 실행 방법

```bash
# 백엔드 시작
cd backend
python -m uvicorn app.main:app --reload

# 각 실험 실행 (별도 터미널)
python phase8_experiments/phase8_epsilon_sweep.py
python phase8_experiments/phase8b_colorspace_test.py
python phase8_experiments/phase8d_parameter_tuning.py
python phase8_experiments/phase9_visual_comparison.py
python phase8_experiments/phase_06_exact_recreation.py
```

## 결론
- Phase 6 (epsilon 0.6, steps 300, C&W)이 현재까지 최적 설정
- VGG-Face와 FaceNet 동시 우회는 추가 연구 필요
- 저주파 공격이 가시적 품질 측면에서 우수
