# Verification Report | 자동미분 무결성 검증

## 1. 목표와 원문 기준

A6-1 PDF 3p 기능 요구사항: 중심차분 epsilon=1e-5, 해석/수치 기울기 상대차 1e-7 이하. 4p 성공 판정표는 1e-7 미만이므로 더 엄격한 미만을 적용했다. 실제 로그는 `../logs/gradient_check.txt`, `../logs/smoke.txt`에 있다.

## 2. 원리

역전파로 구한 해석 기울기 g_a와 독립적인 순전파 중심차분 g_n을 비교한다.

$$g_n=\frac{L(w+\epsilon)-L(w-\epsilon)}{2\epsilon},\quad r=\frac{|g_a-g_n|}{|g_a|+|g_n|}.$$

다른 좌표는 고정하고 하나씩 원래 값에 복구한다. float64 사용. 두 값이 정확히 0이면 r=0으로 정의하고, 분모가 1e-6 미만인 경우에는 절대차도 1e-9 미만인지 검사한다. 모든 비영 분모 좌표에도 상대차 기준을 적용한다. ReLU/LeakyReLU/ELU의 꺾임점은 피하고, Dropout은 동일한 난수 시드로 마스크를 고정한다. 테스트 통과는 지정된 사례의 정확성을 지지하지만 모든 가능한 입력에 대한 형식적 증명은 아니다.

## 3. 실제 결과

| 테스트 | 최대 상대차 | 판정 |
|---|---:|---|
| 기본 사칙연산 및 역연산 | 1.365e-10 | PASS |
| MatMul (2D) | 8.183e-10 | PASS |
| 공유 노드 | 1.893e-11 | PASS |
| Broadcasting 복합 | 6.770e-11 | PASS |
| Linear (입력, W, b) | 1.927e-11 | PASS |
| ReLU | 1.338e-11 | PASS |
| Sigmoid | 2.062e-11 | PASS |
| Softmax | 7.616e-10 | PASS |
| Softmax(axis=0) | 2.002e-11 | PASS |
| MSE / BCE / CE | 9.816e-11 | PASS |
| MLP end-to-end | 1.351e-10 | PASS |
| Tanh / LeakyReLU / ELU / Dropout | 2.632e-10 | PASS |

총 28개 테스트, 237개 좌표, 최대 상대차 **8.183e-10**. near-zero 추가 절대차 검사 8개 포함. 원문 기준 1e-7 미만 충족. 모든 상세 수치는 실행 로그에 남겼다.

## 4. 회귀 검증

공유 그래프에서 a=xw, L=a(a+x), x=2, w=3일 때 dL/dx=48, dL/dw=28. 두 번 backward 후 leaf grad가 96,56으로 누적되고, zero_grad 후 다시 48,28이 된다. SGD 업데이트와 Adam 2-step 수치 테스트, 네 가지 초기화 분산, Dropout train/eval 및 역전파, 극단 logit의 수치 안정성, IDX/gzip/CSV 파서와 잔여 mini-batch가 모두 통과했다. 합성 MNIST 형태 데이터로 end-to-end 학습도 검증했다(원본 MNIST 결과와 구분).

## 5. 구현의 핵심

- 그래프 노드의 data는 순전파 값, grad는 선택한 최종 출력에 대한 미분이다. 스칼라 출력의 시작 seed는 1.
- `_backward`는 연산 시 등록된 국소 VJP. 역위상 순서로 실행하며 동일 노드에 도달한 여러 경로의 기울기를 더한다.
- 행렬곱 Y=XW에 대해 dX=G W^T, dW=X^T G. 브로드캐스트된 편향은 배치축을 합산해 원래 shape으로 복원한다.
- Softmax의 Jacobian J=diag(p)-pp^T 대신 VJP `p*(g-sum(p*g))`를 직접 계산한다.
- 중심차분 검증은 학습 시 사용하지 않는다. 실제 학습은 reverse-mode와 옵티마이저를 사용한다.

## 6. 추가 검증과 재현

```bash
python gradient_check.py
python -m tests.smoke
python -m unittest -v tests.test_regression
```

[중심차분 전체 로그](../logs/gradient_check.txt) · [기본 테스트](../logs/smoke.txt) · [추가 회귀 테스트](../logs/regression.txt)

- `gradient_check.check`는 역전파를 한 번 수행하고 각 좌표를 ±ε만큼 바꿔 두 번 순전파한다. 수치 기울기는 손실값만 사용하며 계산 후 `finally`에서 좌표를 복구한다. 파라미터 수가 P이면 순전파가 2P회 필요해 학습 루프에서 분리했다. 검사를 생략하는 Python 최적화 모드는 허용하지 않는다.
- ReLU는 0에서 미분값을 0으로 정한다. 중심차분은 0을 가로지르지 않는 입력을 사용한다. Softmax는 비균일 상류 기울기로 검증하고, 별도 테스트에서 명시적으로 만든 Jacobian과 대조했다. 클래스 평균이 아닌 배치 평균 CE의 결합 미분은 `(p-one_hot(y))/N`이다.
- `tests/test_regression.py` 7개 테스트가 통과했다. 공유 노드의 1회 실행, 새 그래프와 이전 배치 분리, 다축 편향 shape, 극단 logits, 손상된 IDX와 다운로드 실패, 셔플 후 짝 보존을 확인했다. Adam은 서로 다른 두 텐서에 대해 3회 업데이트한 결과를 과거 기울기의 직접 가중합과 비교했다. 매 스텝마다 t가 한 번 증가하고 zero_grad 후에도 모멘트가 유지됐다.
- 스칼라 `sum(axis=0)` 역전파에서 차원 수 0으로 나누던 오류와 `x=0`에서 `x**0`의 기울기가 NaN이 되던 오류를 수정하고 회귀 테스트에 포함했다. 이 두 경계 사례는 기존 학습 연산에는 사용되지 않았다.
- 이전 환경과 최대 상대차는 같다. 행렬×벡터, 내적, Sigmoid의 개별 상대차는 약 10⁻¹¹ 이하 규모에서 달라졌다. NumPy 버전과 연산 환경이 달라 마지막 자릿수에서 반올림 차이가 생길 수 있다.
