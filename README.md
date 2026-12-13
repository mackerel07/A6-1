# A6-1 | NumPy 미니 딥러닝 프레임워크

Codyssey AI/SW 심화 딥러닝 미션(2026-12-13 확인본, 프로젝트 136002). 동적 계산 그래프의 구현, 수치미분에 의한 검증, 초기화에 따른 학습 차이 실험을 수행한다. 학습 및 데이터 처리에는 NumPy와 Python 표준 라이브러리만, 그림 생성에는 Matplotlib만 사용했다.

## 설치

Python 3.10 이상 권장. 실행 검증 환경: macOS arm64, Python 3.14.4, NumPy 2.4.4, Matplotlib 3.10.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 실행 순서

```bash
python gradient_check.py
python -m tests.smoke
python -m unittest -v tests.test_regression
python train_xor.py
python experiment_regularization.py
python train_mnist.py --download --seed 42 --epochs 1 --batch-size 128 --lr 0.001 --hidden 128 --optimizer adam
```

`train_mnist.py`는 `data/`의 원본 UBYTE 또는 `.gz`를 직접 읽는다. 네트워크가 없는 경우 공식 형식의 파일 네 개를 `data/`에 두고 `python train_mnist.py`를 실행한다. CSV(첫 열 label, 이후 784개 픽셀, 0~255)도 `python train_mnist.py --train-csv data/train.csv --test-csv data/test.csv`로 사용할 수 있다. 학습/평가 분할은 섞지 않는다. 데이터 자체는 저장소에 커밋하지 않는다.

첫 다운로드는 [Google CVDF](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz)에서 시도하고 실패하면 OSSCI 미러를 사용한다. 압축본은 SHA-256을 대조한다. 파일명은 [실험 보고서](reports/experiment_report.md)에 있다. 실행 로그를 저장하려면 명령 끝에 ` | tee logs/mnist.txt`처럼 해당 파일을 지정한다. 학습 스크립트는 그래프와 JSON을 자동으로 갱신한다.

### 평가 시 Zero 초기화만 시연하기

```bash
python train_xor.py --init zero
```

`train_xor.py`의 `main()`에서 선택한 이름을 `experiment(init)`의 두 Linear에 전달한다. 코드에서 직접 바꿀 때도 `experiment('zero')`로 호출하면 된다. 0·50·100 epoch에서 손실 0.693147과 정확도 50%를 확인한다. 단독 실행은 기존 비교 그림과 JSON을 유지한다.

## 재현 조건

- XOR: NumPy `default_rng(42)`, 2→16→1, Adam lr=0.05, full batch 4, 100 epoch. Zero/Random/He의 초기화만 변경한다.
- Gradient Checking: float64, epsilon=1e-5, 상대차 <1e-7, 고정 입력 및 시드.
- MNIST: `--seed 42 --epochs 1 --batch-size 128 --lr 0.001 --hidden 128`; 옵티마이저는 Adam이다.
- 정규화 보너스 실험: seed 42, 43, 44.

## 모듈 구조

- `core/tensor.py`: Tensor, data/grad/_prev/_backward, 동적 그래프, 역위상 순회, VJP, unbroadcast.
- `core/autograd.py`: backward 진입점. `nn`은 core에 의존한다.
- `nn/layers.py`: Linear, ReLU, Sigmoid, Softmax, Sequential, 초기화 4종 및 보너스 레이어.
- `nn/losses.py`: MSE, 안정적인 BCE/CE with logits. `optim`은 레이어 구현을 모르고 Tensor의 data/grad만 사용한다.
- `optim/optimizers.py`: SGD, Adam, 선택적 coupled L2.
- `data_loader.py`: IDX/CSV 파싱, 정규화, mini-batch.
- `gradient_check.py`, `tests/smoke.py`: 수치 검증 및 회귀 테스트.
- `train_xor.py`, `train_mnist.py`, `experiment_regularization.py`: 실험/학습 스크립트.
- `reports/`, `logs/`, `figures/`: 제출 보고서, 실제 실행 로그, 비교 그래프(SVG 및 실행 시 PNG).

## 사용 예시

```python
from core import Tensor
from nn import Linear, ReLU, Sequential, bce_with_logits
from optim import Adam, SGD

x = Tensor(2.)
w = Tensor(3.)
a = x * w
loss = a * (a + x)
loss.backward()
print(x.grad, w.grad)  # 48.0, 28.0

# SGD 한 단계
sgd = SGD([w], lr=0.01)
sgd.zero_grad()
(w**2).backward()
sgd.step()
print(w.data)  # 2.94

# Adam 한 단계
model = Sequential(Linear(2, 16, 'he'), ReLU(), Linear(16, 1, 'he'))
optimizer = Adam(model.parameters(), lr=0.05)
optimizer.zero_grad()
loss = bce_with_logits(model(Tensor([[0, 1]], False)), [[1]])
loss.backward()
optimizer.step()
```

그래프의 중간 grad는 backward마다 초기화되지만 leaf grad는 누적한다. 매 학습 step마다 `zero_grad()` 후 새 순전파 그래프를 만든다. 벡터 출력은 backward seed를 명시한다. 이 프로젝트는 CPU/float64의 교육용 1차 자동미분 엔진이며 고차 미분이나 GPU는 지원하지 않는다.

## 실험 결과 요약

| 항목 | 결과 |
|---|---|
| Gradient check | 28종, 237개 좌표 전부 통과, 최대 상대차 8.183e-10 (< 1e-7) |
| XOR / He | 11 epoch에 정확도 95% 이상 기준 최초 충족, 100 epoch loss 0.001944, 정확도 100% |
| XOR / Zero | epoch 0/50/100 loss 0.693147 고정, 정확도 50% |
| Zero / Random / He 비교 | Random은 18 epoch에 성공, 최종 손실 0.015869 및 정확도 100% |
| SGD / Adam | 수치 업데이트 회귀 테스트 통과 |
| Xavier | 구현 및 분산 테스트 통과 (XOR 비교는 선택이라 제외) |
| MNIST | 1 epoch 테스트 **94.52%** (9,452/10,000), 학습 CE 0.358548, 테스트 CE 0.187416 |
| 보너스 | Inverted Dropout, L2, Tanh/LeakyReLU/ELU 검증 완료. 합성 실험에서 L2와 Dropout 병용 시 테스트 BCE 1.3644 → 0.5688, Dropout 단독은 1.3918 |

![XOR 초기화 비교](figures/initialization_comparison.svg)

[Verification Report](reports/verification_report.md) · [Experiment Report](reports/experiment_report.md)

[기울기 로그](logs/gradient_check.txt) · [XOR 로그](logs/xor.txt) · [MNIST 로그](logs/mnist.txt) · [MNIST 학습 곡선](figures/mnist_loss.png) · [정규화 로그](logs/regularization.txt)
