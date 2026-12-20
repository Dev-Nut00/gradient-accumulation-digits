# 기울기 누적을 이용한 32장 배치 학습 실험

[Colab에서 노트북 열기](https://colab.research.google.com/github/Dev-Nut00/gradient-accumulation-digits/blob/main/digits.ipynb)

## 실행 환경

[digits.ipynb](digits.ipynb)에 필요한 함수가 모두 들어 있다. CPU 런타임에서 실행한다. 데이터는 scikit-learn에 포함된 손글씨 숫자 이미지로 별도 다운로드가 필요 없다.

실험에는 Python 3.12, PyTorch 2.9.1, scikit-learn 1.7.2, NumPy 2.3.5를 사용했다. 로컬 Jupyter 환경에서 필요한 패키지가 없다면 아래 명령으로 설치한다.

```bash
python -m pip install torch==2.9.1 scikit-learn==1.7.2 numpy==2.3.5
```

## 노트북 실행 순서

1. 1~3절의 코드 셀을 위에서부터 실행해 데이터, 모델, 학습 및 평가 함수를 정의한다.
2. A는 32장마다, B는 8장마다 갱신한다. C는 8장씩 네 묶음의 기울기를 모아 한 번 갱신한다. 어느 방법이 A와 가까울지 예측한 뒤 4절의 `results = baseline()`이 있는 셀을 실행한다.
3. 출력에서 첫 32장 직후의 가중치 차이, 총 갱신 횟수, 테스트 정답 수와 정확도를 비교한다. 이때 초기 가중치, A의 첫 갱신 결과와 분할 순서가 `runs/reference.npz`에 저장된다.
4. 5절의 `demo()` 정의 셀을 실행하고 마지막 셀을 `micro = 8`로 실행한다.
5. 4장 조건에서 필요한 묶음 수와 손실 비중을 먼저 예측한다. 마지막 셀의 `micro = 8`을 `micro = 4`로 바꾸고 그 셀만 다시 실행한다. 처음 32장에 대한 갱신 횟수와 A 대비 최대 차이를 확인한다.

실행 결과는 현재 작업 폴더의 `runs/`에 저장된다. 런타임이 초기화되면 첫 번째 셀부터 다시 실행한다.
