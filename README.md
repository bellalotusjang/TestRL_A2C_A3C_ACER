# A2C / A3C / ACER 비교 실습 — LunarLander-v3

강화학습 Actor-Critic 계열 알고리즘 세 가지를 동일한 환경과 조건에서 직접 구현하고 비교한 실습 프로젝트.

---

## 환경

| 항목 | 내용 |
|------|------|
| 환경 | LunarLander-v3 (Gymnasium) |
| 상태 공간 | 8차원 (위치, 속도, 각도, 각속도, 다리 접촉) |
| 행동 공간 | 4가지 (없음, 왼쪽, 메인, 오른쪽 엔진) |
| 성공 기준 | 에피소드 보상 +200 이상 |

---

## 알고리즘 요약

| 알고리즘 | 핵심 아이디어 | 특징 |
|----------|--------------|------|
| A2C | 동기적 Actor-Critic | 단순하고 안정적 |
| A3C | 비동기 병렬 워커 | 빠른 학습 |
| ACER | 경험 재생 + 중요도 샘플링 | 샘플 효율 높음 |

---

## 공통 하이퍼파라미터

모든 알고리즘에 동일하게 적용.

```python
ENV_NAME      = "LunarLander-v3"
LEARNING_RATE = 5e-5
GAMMA         = 0.99
HIDDEN_DIM    = 128
MAX_EPISODES  = 300
N_STEPS       = 5
ENTROPY_COEF  = 0.01
VALUE_COEF    = 0.5
MAX_GRAD_NORM = 0.3
SEED          = 42
```

---

## 실험 결과

300 에피소드 기준 결과.

| 항목 | A2C | A3C | ACER |
|------|-----|-----|------|
| 최종 50ep 평균 보상 | -179.8 | -212.4 | -185.1 |
| 최대 에피소드 보상 | 61.0 | 68.2 | -30.6 |
| 최종 50ep 표준편차 | 113.6 | 123.3 | 103.5 |
| 성공률 (보상 200+) | 0% | 0% | 0% |
| 총 훈련 시간 | 81.2초 | 75.9초 | 171.8초 |

### 항목별 1위

- 최고 성능 — A2C (-179.8점)
- 가장 안정 — ACER (표준편차 103.5)
- 가장 빠름 — A3C (75.9초)

---

## 결과 해석
<img width="2083" height="1521" alt="comparison_result" src="https://github.com/user-attachments/assets/1f8835b7-e95c-461b-88b4-88c92eabbc47" />


300 에피소드로는 세 알고리즘 모두 착륙 성공(+200점)에 도달하지 못했다. LunarLander-v3는 수렴까지 통상 1000 에피소드 이상이 필요한 환경이라 이 실험은 학습 초반부의 경향성 비교로 보는 게 맞다.

A2C가 최종 평균 기준으로 가장 높은 점수를 기록했다. 단순하고 안정적인 구조가 초반 학습에서 유리하게 작용한 것으로 보인다.

A3C는 가장 빠르게 훈련이 끝났지만 성능은 셋 중 가장 낮았다. 스레드 기반 구현 특성상 GIL로 인해 진정한 병렬 처리가 되지 않아 비동기 업데이트의 이점이 제대로 발휘되지 못한 영향이 있다. 실제 멀티프로세스 구현으로 바꾸면 결과가 달라질 수 있다.

ACER는 훈련 시간이 171.8초로 가장 길었지만 표준편차가 103.5로 가장 낮았다. 경험 재생으로 인한 추가 업데이트 때문에 시간이 오래 걸렸고, 그 덕분에 안정성은 셋 중 가장 높게 나왔다. 에피소드 수를 늘릴수록 샘플 효율 이점이 두드러질 것으로 예상된다.
<img width="1484" height="731" alt="evaluation_result" src="https://github.com/user-attachments/assets/a893097e-ec34-48a5-b760-656c9361e24d" />

해당 그래프는 각 알고리즘당 lr 민감도를 수식화 해보았다.
<img width="1484" height="731" alt="lr_sensitivity" src="https://github.com/user-attachments/assets/7cc19ba9-1028-42ae-b58b-83fad78f8f14" />

---

## 한계 및 개선 방향

- 에피소드 수 부족 — 1000 에피소드 이상으로 늘리면 수렴 여부를 제대로 비교할 수 있다
- A3C 구현 — threading 대신 multiprocessing으로 교체하면 진짜 병렬 처리가 된다
- 하이퍼파라미터 튜닝 — 학습률, 워커 수, 버퍼 크기 등을 알고리즘별로 최적화하면 공정한 비교가 가능하다
- 비교 대상 확장 — PPO, SAC와 함께 비교하면 현재 주류 알고리즘과의 차이를 확인할 수 있다

---

## 파일 구조

```
.
├── A2C_A3C_ACER_LunarLander_비교실습.ipynb   # 전체 실습 노트북
├── comparison_result.png                      # 학습 곡선 비교 그래프
├── evaluation_result.png                      # 최종 평가 결과 그래프
└── lr_sensitivity.png                         # 학습률 민감도 실험 그래프
```

---

## 실행 방법

```bash
pip install gymnasium[box2d] torch matplotlib numpy
```

설치 후 노트북을 위에서부터 순서대로 전체 실행하면 됨
