# GA-DCGCN-GRU: Amazon Reviews'23 All Beauty Rating Prediction

이 프로젝트는 Amazon Reviews'23 All Beauty 데이터를 대상으로 평점 예측(Rating Prediction)을 수행하는 연구 개발 프로젝트입니다. 주요 목표는 원 논문의 DCGCN-GRU baseline을 구현하고, 이후 Graph Attention과 Gated Adaptive Fusion을 결합한 GA-DCGCN-GRU 모델을 개발하는 것입니다.

## 프로젝트 목적

- Amazon Reviews'23 All Beauty 데이터를 활용한 평점 예측 모델 개발
- 기존 DCGCN-GRU 기반 baseline 학습 및 정량 평가
- 이후 GAT 기반 그래프 학습 및 Gated Adaptive Fusion 개선 모델 구현 계획

## 데이터셋

- 데이터셋: Amazon Reviews'23
- 카테고리: All Beauty
- 주요 열: `user_id`, `parent_asin`, `rating`, `timestamp`
- 목표: 사용자-아이템 평점 예측

## 작업 내용

1. 데이터 준비 파이프라인 구현
2. baseline 모델 학습/평가 파이프라인 구축
3. 평가 지표: MSE, RMSE, MAE, Accuracy

## baseline 모델

- `GlobalMeanBaseline`: 훈련 평점의 전체 평균만 예측하는 단순 baseline
- `UserItemMeanBaseline`: 사용자 및 아이템 평균을 결합한 fallback baseline
- `MatrixFactorizationRegressor`: 사용자/아이템 임베딩 기반 MSE regression
- `DeepCrossingBaseline`: 사용자/아이템 임베딩 결합 후 Residual MLP로 평점 예측

## 개발 환경

1. Python 가상환경 생성

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. 의존성 설치

```bash
pip install -r requirements.txt
```

## 데이터 준비

```bash
python scripts/prepare_data.py
```

## baseline 학습

```bash
python scripts/train_baseline.py --model mf
```

## baseline 평가

```bash
python scripts/evaluate_baseline.py --model mf --checkpoint checkpoints/baselines/mf_best.pt
```

## 결과 파일 위치

- `outputs/results/baseline_results.csv`
- `outputs/figures/` 디렉토리 내 EDA 시각화 파일

## 다음 단계 예정

1. DCGCN-GRU strong baseline 구현
2. GAT 적용 모델 구현
3. Gated Adaptive Fusion 적용
4. 2×2 ablation study 수행
