# Experiment Report | 초기화와 신경망 학습

## 1. 초기화 실험 설계

PDF 3~4p: Zero, Random, He의 Loss를 비교하고, Xavier를 구현한다. XOR의 He 초기화 성공 기준은 100 epoch 내 loss<0.1 또는 accuracy>=95%, Zero는 50 epoch 후 감소 없음이다.

동일한 XOR 4개 표본, 2→16→1 MLP(ReLU, 출력 logits), 모든 bias 0, 평균 BCE with logits, Adam lr=0.05, beta=(0.9,0.999), 100 epoch(매 epoch full batch 4, 총 100 step), seed=42. 초기화만 변경. Random과 He는 동일한 표준정규 난수에서 각 분포의 표준편차를 곱한다. epoch 0은 업데이트 전, 이후는 업데이트 후 평가값이다.

| 초기화 | 분산 | 표준편차 | 의미 |
|---|---|---|---|
| Zero | 0 | 0 | 실패 대조군 |
| Random | 1 | 1 | 표준정규 무보정 |
| He | 2/fan_in | sqrt(2/fan_in) | ReLU 제곱평균 보존을 목표 |
| Xavier | 2/(fan_in+fan_out) | sqrt(2/(fan_in+fan_out)) | 순전파/역전파 균형 근사 |

독립적인 평균 0 가중치라는 가정에서 E[z²]=fan_in Var(w) E[x²]. ReLU의 대칭 입력은 제곱평균을 절반으로 줄이므로 He의 분산은 2/fan_in. Xavier는 선형 근사에서 fan_in과 fan_out의 신호 배율 평균을 1로 설정한 절충이다. 초기화는 학습 시작 시 한 번 수행하며, 이후 가중치는 옵티마이저가 갱신한다.

## 2. XOR 실측 결과

| 방법 | Epoch 0 | Epoch 5 | Epoch 50 | Epoch 100 | 최종 정확도 | 최초 성공 epoch |
|---|---:|---:|---:|---:|---:|---:|
| Zero | 0.693147 | 0.693147 | 0.693147 | 0.693147 | 50% | 없음 |
| Random | 0.951162 | 0.723507 | 0.152779 | 0.015869 | 100% | 18 |
| He | 0.728651 | 0.655826 | 0.044097 | 0.001944 | 100% | 11 |

![초기화 비교](../figures/initialization_comparison.svg)

He는 기준을 충족했다. XOR은 표본이 4개이므로 95% 이상의 정확도는 4개 모두 정분류(100%)와 같다. 최종 확률(00,01,10,11)은 [0.0030,0.9973,0.9991,0.0011]. Zero는 모든 은닉 활성과 ReLU의 0에서의 미분이 0이며 균형 라벨 때문에 출력 편향 기울기도 0이라 멈췄다. 이 실험에서는 He가 Random보다 더 빠르게 수렴했으나 모든 데이터, 초기 시드, 구조에서 He가 더 우수하다는 결론은 아니다. Xavier는 구현 필수, 비교 선택이므로 비교군에서 제외했다. `../logs/xor.txt` 및 `train_xor.py` 참조.

### 네 입력의 예측

각 셀은 클래스 1 확률이다. 0.5 이상이면 1로 분류한다.

| 입력 | 정답 | Zero | Random | He |
|---|---:|---:|---:|---:|
| 00 | 0 | 0.5000 | 0.0190 | 0.0030 |
| 01 | 1 | 0.5000 | 0.9820 | 0.9973 |
| 10 | 1 | 0.5000 | 0.9867 | 0.9991 |
| 11 | 0 | 0.5000 | 0.0127 | 0.0011 |

첫 층은 입력이 2개라 He와 Random의 표준편차가 모두 1이다. 같은 시드에서 두 조건의 차이는 출력층 표준편차(He 약 0.354, Random 1)에서 생긴다. Zero에서는 뉴런들이 같은 출력을 내고 동일한 기울기를 받아 대칭이 깨지지 않는다. 전체 비교는 `python train_xor.py`, 실패 시연은 `python train_xor.py --init zero`로 재현한다. [초기화 로그](../logs/xor.txt) · [Zero 시연](../logs/zero.txt)

## 3. 원본 MNIST 분류

**1 epoch 테스트 정확도 94.52%**로 목표 80%를 14.52%p 넘었다. 기존 설정 그대로 한 번 학습했다. 테스트 세트로 설정을 선택하거나 가중치를 갱신하지 않았다.

| 분할 | 이미지 | 라벨 | 표본 수 |
|---|---|---|---:|
| 학습 | [train-images-idx3-ubyte.gz](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) | [train-labels-idx1-ubyte.gz](https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz) | 60,000 |
| 테스트 | [t10k-images-idx3-ubyte.gz](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz) | [t10k-labels-idx1-ubyte.gz](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz) | 10,000 |

Google CVDF 미러에서 브라우저로 받은 원본을 `data/`에 두고 실행했다. gzip 해제 후 big-endian IDX의 magic number(이미지 2051, 라벨 2049), 28×28 크기, 바이트 길이, 표본 수와 라벨 범위 0~9를 확인했다. NumPy로 784차원 float64 배열로 펼쳐 255로 나눴다. 학습 인덱스만 섞고 동일 인덱스로 이미지와 라벨을 묶었다.

| 항목 | 설정 및 실측값 |
|---|---|
| 모델 | Linear(784→128, He) → ReLU → Linear(128→10, Xavier), 편향 0 |
| 손실과 최적화 | logits 기반 categorical CE, Adam, lr 0.001, β₁ 0.9, β₂ 0.999, ε 1e-8 |
| 학습 | seed 42, 배치 128, 469회 업데이트, 마지막 96장 |
| 학습 CE | 0.358548, 업데이트 직전 배치 손실을 표본 수로 가중 평균 |
| 테스트 CE | 0.187416, 최종 가중치로 10,000장 평가, 배치 512 |
| 테스트 분류 | 정답 9,452장, 오답 548장 |
| 시간 | 학습 0.4993초, 평가 0.0540초, 파일 검증 및 로드 포함 총 0.6958초. 다운로드와 그림 저장 제외 |

![MNIST 배치별 학습 손실과 20회 이동평균](../figures/mnist_loss.png)

첫 20개 배치의 평균 CE는 1.5569, 마지막 20개는 0.1895였다. 학습 평균에는 초기 모델의 높은 손실이 포함되고 테스트는 마지막 모델만 평가하므로 두 값의 차이를 일반화 격차로 해석할 수 없다. 한 시드, 한 epoch의 결과이며 기기와 수치 라이브러리에 따라 시간과 끝자리가 달라질 수 있다.

```bash
python train_mnist.py --seed 42 --epochs 1 --batch-size 128 --lr 0.001 --hidden 128 --optimizer adam
```

파일이 없으면 `--download`를 추가한다. [실측 로그와 SHA-256](../logs/mnist.txt) · [469개 배치 손실과 시간](../logs/mnist_results.json)

## 4. 보너스: 정규화 실험

합성 이진 분류 20개 특성(유효 2개, 잡음 18개), 학습 80개 중 20% 라벨 뒤집기, 깨끗한 독립 테스트 1000개, 20→128→1 ReLU MLP, He/Xavier, Adam lr=.01, 200 epoch. 데이터 시드 42, 43, 44마다 가중치 시드는 +100, 마스크 시드는 +200으로 고정해 비교했다. Inverted Dropout p=.35, coupled L2 lambda=.02(AdamW와 다른 방식, bias 포함). 학습 시 mask/(1-p), 평가 시 항등. L2는 g+lambda*W를 옵티마이저로 전달한다. 평가 손실은 패널티를 제외한 BCE이며 아래 수치는 세 시드 평균이다.

| 조건 | Train BCE | Test BCE | Train acc | Test acc |
|---|---:|---:|---:|---:|
| Baseline | .0007 | 1.3644 | 100% | 69.73% |
| L2 | .1061 | .5772 | 100% | 71.63% |
| Dropout | .0009 | 1.3918 | 100% | 70.93% |
| Both | .1132 | .5688 | 100% | 72.33% |

![정규화 실험](../figures/regularization_comparison.svg)

L2와 결합 조건은 시험 BCE 및 정확도를 개선했다. Dropout 단독은 정확도는 약간 개선했으나 시험 BCE는 오히려 악화했다. 정규화의 효과는 강도와 데이터에 따라 달라진다. 별도 실험으로 Tanh, LeakyReLU, ELU의 역전파를 수치 검증했다. 로그: `../logs/regularization.txt`.

기준 모델은 학습 정확도 100%에도 테스트 정확도가 69.73%였다. 병용 시 정확도 격차가 30.27%p에서 27.67%p로 줄었다. 합성 데이터 3개 시드에서 확인한 경향이므로 MNIST에도 같은 개선 폭이 나타난다고 단정할 수 없다. [세 시드 실행 로그](../logs/regularization.txt)
