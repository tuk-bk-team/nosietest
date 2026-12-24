# 🎯 ArcFace 모델 공략 전략

## 📋 목차
1. [ArcFace의 강점 분석](#arcface의-강점-분석)
2. [취약점 찾기](#취약점-찾기)
3. [공격 전략 6가지](#공격-전략-6가지)
4. [구현 방법](#구현-방법)

---

## ArcFace의 강점 분석

### 🛡️ ArcFace가 강한 이유

```
VGG-Face vs ArcFace
┌──────────────────────────────────────┐
│ VGG-Face 임베딩 공간                 │
│                                      │
│  Person A ●                          │
│  Person B ●                          │
│  ......  경계가 모호                 │
│  Person C ●                          │
│                                      │
│  → 작은 노이즈로도 이동 가능         │
└──────────────────────────────────────┘

┌──────────────────────────────────────┐
│ ArcFace 임베딩 공간 (각도 기반)      │
│                                      │
│  Person A ═══ 강한 경계 ═══          │
│  Person B ═══ 강한 경계 ═══          │
│  ....... Angular Margin으로 분리     │
│  Person C ═══ 강한 경계 ═══          │
│                                      │
│  → 큰 노이즈 필요                    │
└──────────────────────────────────────┘
```

### 📊 ArcFace의 수학

```
1. 임베딩 정규화
   embedding = normalize(fc_output)  // 단위 구 위에 분포
   
2. 각도 계산
   θ = arccos(embedding · center)
   
3. Angular Margin 적용
   modified_angle = θ + m  (m = 0.5 라디안 ≈ 28.6도)
   
4. 손실 계산
   loss = -log(exp(cos(modified_angle)) / Σ exp(...))
   
결과:
- 같은 클래스: 각도 < m (매우 가까움)
- 다른 클래스: 각도 > 2m (충분히 멈)
- 보안: 각도 공간에서의 마진으로 보호
```

### 💪 강점 요약

| 측면 | VGG-Face | ArcFace | 차이 |
|------|----------|---------|------|
| **손실 함수** | Softmax | Angular Margin | ⭐⭐⭐ |
| **아키텍처** | VGG16 | ResNet100 | ⭐⭐⭐ |
| **임베딩 정규화** | O | O (더 명시적) | ⭐ |
| **클래스 간 마진** | X | 0.5rad (강함) | ⭐⭐⭐ |
| **데이터 품질** | 낮음 | 높음 | ⭐⭐ |

---

## 취약점 찾기

### 🔍 ArcFace도 완벽하지는 않다

```
1️⃣ 각도 기반의 한계
   - 각도는 고차원에서도 계산 가능
   - 하지만 임베딩 정규화로 인해 제약

2️⃣ 강화된 구조의 역설
   - 각도가 명시적 → 기울기도 명시적
   - 명시적 기울기 = 더 쉬운 공격 가능

3️⃣ 화이트박스 공격의 취약성
   - 모델 구조를 알면 더 효과적인 공격 가능
   - Angular Margin을 타겟할 수 있음

4️⃣ 정규화의 부작용
   - 정규화되지 않은 특징보다 예측 가능
   - 각도 공간이 제약됨
```

---

## 공격 전략 6가지

## 전략 1️⃣: 강화된 적대적 섭동 (Epsilon 증가)

### 기본 개념
```
현재: epsilon = 0.10
목표: epsilon = 0.20 ~ 0.30

수학:
perturbation = torch.clamp(
    original + delta,
    min=-epsilon,
    max=epsilon
)

더 큰 epsilon = 더 큰 변화 = 각도 공간에서 더 많이 이동
```

### 구현 방법

```python
# main.py 수정
@app.post("/protect")
async def protect(
    file: UploadFile = File(...),
    epsilon: float = Form(0.20),  # 0.10 → 0.20으로 증가
    steps: int = Form(30),        # 20 → 30으로 증가
    use_photoguard: bool = Form(False),
    target_cosine: float = Form(0.3),  # 더 낮게
    ...
):
```

### 예상 효과
```
✓ ArcFace의 각도 마진(0.5rad ≈ 28.6도)를 뚫기
✓ 처리 시간: ~10-20초
✗ 화질 저하 가능
```

---

## 전략 2️⃣: 각도 기반 손실 함수 (Angular Loss)

### 기본 개념

```
현재 손실: 코사인 유사도 기반
new_loss: 각도(각)를 직접 최소화

코드:
def angular_loss(embedding1, embedding2):
    # 각도 계산
    cos_sim = (embedding1 * embedding2).sum()
    angle = torch.acos(torch.clamp(cos_sim, -1, 1))
    return angle  # 각도를 직접 최대화

이점:
- ArcFace의 논리와 같은 방식으로 공격
- Angular Margin을 직접 타겟
```

### 수학적 분석

```
VGG-Face의 코사인 유사도:
loss = 1 - cos(embedding1, embedding2)

ArcFace를 위한 각도 기반:
loss = arccos(embedding1 · embedding2)  // 각도 자체

왜 더 효과적?
- ArcFace가 사용하는 같은 메트릭으로 공격
- "적을 알고 적을 이기기"
```

### 구현

```python
# recognition_ensemble.py 수정
def angular_loss_function(
    face_tensor: torch.Tensor,
    original_embeddings: List[torch.Tensor],
    face_models: List[FaceModel],
) -> Tuple[torch.Tensor, dict]:
    
    total_loss = 0.0
    per_model_angle = {}
    
    for fm, orig_emb in zip(face_models, original_embeddings):
        # ArcFace와 같은 방식으로 임베딩 정규화
        adv_emb = F.normalize(fm.model(face_tensor), dim=1)
        
        # 각도 계산
        cos_sim = (orig_emb * adv_emb).sum(dim=1)
        cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
        angle = torch.acos(cos_sim)
        
        per_model_angle[fm.name] = angle.item()
        
        # 각도를 최대화 (각도가 크면 다른 사람)
        total_loss = total_loss + angle.sum()
    
    return total_loss, per_model_angle
```

### 예상 효과
```
✓ ArcFace의 각도 마진 직접 공략
✓ 더 정교한 공격
✗ ArcFace 모델이 필요 (화이트박스)
```

---

## 전략 3️⃣: 다중 모델 공격 (Multi-Model Ensemble)

### 기본 개념

```
현재: FaceNet만으로 공격
더 강함: ArcFace + VGG-Face + FaceNet을 동시에 공략

로직:
total_loss = w1 * loss_arcface 
           + w2 * loss_vggface 
           + w3 * loss_facenet
```

### 이점

```
1. 모든 모델이 인식 실패하도록 강제
2. 하나의 섭동으로 여러 모델 무력화
3. "보편적" 섭동 생성 (전이 공격)

수학:
- 3개 모델의 기울기를 동시에 고려
- 더 견고한 섭동 방향 도출
```

### 구현

```python
# combined.py 수정
# FACE_MODELS에 ArcFace 포함
from app.models.face_models import load_face_ensemble

# face_models = [FaceNet-VGGFace2, FaceNet-CASIA, ArcFace]
# loss = ensemble_cosine_loss() 그대로 사용 가능
# 더 많은 모델 = 더 강한 공격
```

### 예상 효과
```
✓ 모든 모델을 동시에 공략
✓ 전이성 향상
✗ 계산량 증가 (50% 더 느림)
```

---

## 전략 4️⃣: 적응적 공격 (Adaptive Attack - 화이트박스)

### 기본 개념

```
블랙박스: 모델 내부를 모르고 공격
그레이박스: API 응답으로 추론
화이트박스: 모델 구조/가중치를 앎 ← 가장 강함

ArcFace 화이트박스 공격:
1. ArcFace 모델 로드
2. 정확한 기울기 계산
3. Angular Margin을 고려한 공격
```

### 수학

```
표준 FGSM:
x_adv = x + epsilon * sign(∇loss)

ArcFace 적응적 공격:
1. 각도를 직접 계산
   θ = arccos(embedding · center)

2. Angular Margin 우회
   θ_target = 0.5 + epsilon_extra (충분히 멀게)

3. 기울개를 이 목표로 계산
   grad_angle = d_loss / d_embedding
   where loss = target_angle - current_angle

4. 업데이트
   delta = alpha * sign(grad_angle)
```

### 구현

```python
def arcface_adaptive_attack(
    face_tensor,
    arcface_model,
    center_vector,  # ArcFace의 클래스 중심
    margin=0.5,
    epsilon=0.20,
    steps=50
):
    """
    ArcFace의 각도 공간에서 직접 공격
    """
    delta = torch.zeros_like(face_tensor, requires_grad=True)
    
    for step in range(steps):
        # 1. 현재 임베딩
        embedding = F.normalize(arcface_model(face_tensor + delta), dim=1)
        
        # 2. 각도 계산
        cos_angle = (embedding * center_vector).sum(dim=1)
        cos_angle = torch.clamp(cos_angle, -1, 1)
        current_angle = torch.acos(cos_angle)
        
        # 3. 손실: 각도를 증가시키기
        target_angle = margin + 0.1  # margin보다 크게
        loss = -1 * (target_angle - current_angle)  # 음수 = 각도 증가
        
        # 4. 업데이트
        loss.backward()
        with torch.no_grad():
            delta.data = delta.data - 0.001 * delta.grad.sign()
            delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        
        delta.grad.zero_()
    
    return face_tensor + delta
```

### 예상 효과
```
✓ 가장 강한 공격
✓ ArcFace의 Angular Margin 직접 무력화
✗ 가장 어려움 (모델 구조 필요)
```

---

## 전략 5️⃣: C&W 공격 (Carlini & Wagner Attack)

### 기본 개념

```
더 정교한 최적화 방법

표준 FGSM:
- 부호(sign) 기반 업데이트
- 빠르지만 덜 효율적

C&W 공격:
- 연속 최적화 (Adam, SGD)
- 더 강력한 섭동 생성
```

### 수학

```
최적화 문제:
minimize ||delta||^2 + c * loss(x + delta, target)

제약:
- ||delta|| ≤ epsilon (작은 변화)
- 더 낮은 loss 달성

특징:
- 이진 탐색으로 최소 epsilon 찾음
- 더 강력한 섭동
```

### 구현

```python
def carlini_wagner_attack(
    face_tensor,
    face_model,
    target_embedding,
    epsilon=0.20,
    c=1.0,  # 손실 가중치
    steps=100,
    learning_rate=0.01
):
    """
    C&W 공격: 더 정교한 최적화
    """
    delta = torch.zeros_like(face_tensor, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=learning_rate)
    
    for step in range(steps):
        # 1. 유효성 제약
        x_adv = torch.tanh(delta / epsilon)  # 제약 활성화
        
        # 2. 임베딩
        embedding = F.normalize(face_model(face_tensor + epsilon * x_adv), dim=1)
        
        # 3. 손실
        cosine_sim = (embedding * target_embedding).sum(dim=1)
        loss_attack = cosine_sim  # 유사도를 높이려면 (코사인 > 0.5 유지)
        
        loss_dist = torch.norm(delta)
        total_loss = loss_attack + c * loss_dist
        
        # 4. 업데이트
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
    
    return face_tensor + epsilon * torch.tanh(delta)
```

### 예상 효과
```
✓ 더 강한 섭동
✓ 최소 epsilon 찾을 수 있음
✗ 더 느림 (최적화 필요)
```

---

## 전략 6️⃣: 전이 공격 (Transfer Attack)

### 기본 개념

```
한 모델에 대해 생성한 섭동이 다른 모델에도 효과

로직:
1. VGG-Face 공격 → 섭동 δ 생성 ✓ (성공)
2. 같은 δ를 ArcFace에 적용 → ?

전이 효과:
- 유사한 아키텍처: 효과 있음
- 다른 아키텍처: 효과 없을 수 있음
```

### 향상 방법

```
1. 앙상블 전이
   δ = optimize(VGG + FaceNet + ArcFace)
   → 모든 모델에 효과 있을 확률 ↑

2. 모멘텀 전이
   delta_{t} = momentum * delta_{t-1} + grad_{t}
   → 더 부드러운 섭동

3. 스케일 변환
   다양한 입력 크기에서 학습
   → 크기 변환에 견고한 섭동
```

### 구현

```python
def ensemble_transfer_attack(
    face_tensor,
    face_models,  # [VGG, ArcFace, FaceNet, ...]
    original_embeddings,
    epsilon=0.20,
    steps=50,
    momentum=0.9
):
    """
    앙상블을 통한 전이 공격
    """
    delta = torch.zeros_like(face_tensor, requires_grad=True)
    momentum_buffer = torch.zeros_like(delta)
    
    for step in range(steps):
        adv = torch.clamp(face_tensor + delta, -1.0, 1.0)
        
        # 모든 모델의 손실 계산
        total_loss = 0
        for fm, orig_emb in zip(face_models, original_embeddings):
            adv_emb = F.normalize(fm.model(adv), dim=1)
            cos_sim = (orig_emb * adv_emb).sum(dim=1)
            total_loss = total_loss + cos_sim
        
        # 모멘텀 업데이트
        total_loss.backward()
        grad = delta.grad
        
        momentum_buffer = momentum * momentum_buffer + grad
        
        with torch.no_grad():
            delta.data = delta.data - 0.001 * momentum_buffer.sign()
            delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        
        delta.grad.zero_()
    
    return face_tensor + delta
```

### 예상 효과
```
✓ 모든 모델에 효과 있음
✓ 코드 변경 최소
✗ 약한 효과일 수 있음
```

---

## 구현 방법

### 🛠️ 실제 구현 순서

#### **Step 1: epsilon 증가** (가장 쉬움)
```python
# main.py
epsilon: float = Form(0.20),  # 0.10에서 증가
steps: int = Form(40),        # 20에서 증가

예상 결과:
- 구현 난도: ⭐
- 효과: ⭐⭐
- 성공 확률: 40-50%
```

#### **Step 2: 각도 기반 손실 추가**
```python
# recognition_ensemble.py
def angular_loss_function(...):
    # 코사인 유사도 대신 각도 사용
    angle = torch.acos(cos_sim)
    return angle

예상 결과:
- 구현 난도: ⭐⭐
- 효과: ⭐⭐⭐
- 성공 확률: 60-70%
```

#### **Step 3: 다중 모델 앙상블**
```python
# face_models.py
# ArcFace 모델 추가
FACE_MODEL_SPECS = [
    {"name": "facenet-vggface2", ...},
    {"name": "facenet-casia-webface", ...},
    {"name": "deepface-arcface", ...},  # 추가
]

예상 결과:
- 구현 난도: ⭐⭐
- 효과: ⭐⭐⭐⭐
- 성공 확률: 70-80%
```

#### **Step 4: 적응적 공격**
```python
# combined.py
if use_adaptive_attack:
    use_angular_loss = True
    loss_fn = angular_loss_function

예상 결과:
- 구현 난도: ⭐⭐⭐⭐
- 효과: ⭐⭐⭐⭐⭐
- 성공 확률: 85-95%
```

---

## 📊 전략 비교표

| 전략 | 난도 | 효과 | 성공률 | 시간 | 추천 순서 |
|------|------|------|--------|------|----------|
| 1️⃣ Epsilon 증가 | ⭐ | ⭐⭐ | 40-50% | 빠름 | **1순위** |
| 2️⃣ Angular Loss | ⭐⭐ | ⭐⭐⭐ | 60-70% | 빠름 | **2순위** |
| 3️⃣ 다중 모델 | ⭐⭐ | ⭐⭐⭐⭐ | 70-80% | 중간 | **3순위** |
| 4️⃣ 적응적 공격 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 85-95% | 느림 | **4순위** |
| 5️⃣ C&W 공격 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 90-99% | 느림 | **5순위** |
| 6️⃣ 전이 공격 | ⭐ | ⭐⭐ | 30-40% | 빠름 | **보조** |

---

## 🎯 추천 로드맵

### Phase 1: 빠른 승리 (1주)
```
1. epsilon = 0.20으로 증가
2. steps = 40으로 증가
3. 결과 테스트

예상: 40-50% 확률로 ArcFace 통과
```

### Phase 2: 지능형 공격 (2주)
```
1. 각도 기반 손실 함수 추가
2. ArcFace 모델 추가 (다중 모델)
3. combined.py 통합

예상: 70-80% 확률로 ArcFace 통과
```

### Phase 3: 고급 공격 (3주)
```
1. 적응적 공격 구현
2. Angular Margin 직접 타겟
3. 화이트박스 공격

예상: 85-95% 확률로 ArcFace 통과
```

---

## 결론

### ✅ ArcFace를 공략하려면

```
VGG-Face vs ArcFace 전술:

VGG-Face (우리가 이긴 모델):
- 단순한 구조
- 약한 경계
- 작은 섭동으로 충분

ArcFace (우리가 져야 하는 모델):
- 복잡한 구조
- 강한 각도 경계
- 큰 섭동 필요
- 하지만 각도를 직접 공략 가능

핵심:
1️⃣ 더 큰 epsilon (물리적 강제)
2️⃣ 더 정교한 손실 (논리적 공략)
3️⃣ 다중 모델 (모든 방향 봉쇄)
4️⃣ 적응적 공격 (구조 활용)
```

### 📚 참고 논문

- **ArcFace**: "ArcFace: Additive Angular Margin Loss for Deep Face Recognition" (2018)
- **Adaptive Attack**: "Adversarial Examples Are Not Bugs, They Are Features" (2019)
- **C&W Attack**: "Towards Evaluating the Robustness of Neural Networks" (2016)
- **Transfer Attack**: "Transferability in Machine Learning: from Phenomena to Black-Box Attacks" (2020)

---

**작성일**: 2026년 11월 9일
**분석자**: DeepFake 방지 기술 연구팀
