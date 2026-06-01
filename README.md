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

이전 baseline 모델은 전체 테스트와 warm-start 테스트를 모두 평가합니다. warm-start는 user_idx와 item_idx가 모두 train set에 존재하는 테스트 샘플을 의미하며, cold-start 문제를 분리해서 해석할 수 있도록 돕습니다.

```bash
python scripts/train_baseline.py --model global_mean
python scripts/train_baseline.py --model user_item_mean
python scripts/train_baseline.py --model mf
python scripts/train_baseline.py --model deep_crossing
```

## DCGCN-GRU strong baseline

DCGCN-GRU는 사용자-아이템 그래프, GCN, GRU 시퀀스 인코딩, Deep Crossing residual MLP를 결합한 strong baseline입니다. 그래프는 `data/processed/graph.pt`의 train set bipartite graph를 사용하고, valid/test 시에는 train history 기반 sequence만 사용하여 데이터 누수를 방지합니다.

학습:
```bash
python scripts/train_dcgcngru.py
```

저장된 checkpoint로 평가:
```bash
python scripts/evaluate_dcgcngru.py --checkpoint checkpoints/dcgcngru/dcgcngru_best.pt
```

## Graph Model Ablation

본 프로젝트에서는 DCGCN-GRU 기준 모델을 확장하여 graph encoder와 fusion 방식을 비교하는 ablation study를 지원합니다.

모델 후보:
- `dcgcngru`: GCN + concat fusion
- `dcgcngru_gate`: GCN + gated adaptive fusion
- `dagcngru`: GAT + concat fusion
- `ga_dcgcngru`: GAT + gated adaptive fusion

학습:
```bash
python scripts/train_graph_model.py --model ga_dcgcngru
```

Checkpoint 기반 평가:
```bash
python scripts/evaluate_graph_model.py --model ga_dcgcngru --checkpoint checkpoints/graph_models/ga_dcgcngru_best.pt
```

전체 ablation 실행:
```bash
python scripts/run_ablation.py
```

gate weight summary:
- `outputs/results/gate_weights_summary.csv`

## 결과 정리

새로운 clean 결과 파일을 생성하려면 다음을 실행합니다:
```bash
python scripts/clean_results.py
```

생성되는 파일:
- `outputs/results/graph_model_results_clean.csv`
- `outputs/results/gate_weights_summary_clean.csv`
- `outputs/results/baseline_results_clean.csv`
- `outputs/results/final_comparison_table.csv`

## 결과 시각화

보고서용 그래프를 만들려면 다음을 실행합니다:
```bash
python scripts/plot_results.py
```

생성되는 그림 파일:
- `outputs/figures/full_rmse_comparison.png`
- `outputs/figures/warm_start_rmse_comparison.png`
- `outputs/figures/graph_ablation_rmse.png`
- `outputs/figures/gate_weights_comparison.png`
- `outputs/figures/fallback_ratio_comparison.png`

## 결과 파일 위치

- `outputs/results/baseline_results.csv`
- `outputs/results/dcgcngru_results.csv`
- `outputs/figures/` 디렉토리 내 EDA 시각화 파일

## 다음 단계 예정

1. DCGCN-GRU strong baseline 구현
2. GAT 적용 모델 구현
3. Gated Adaptive Fusion 적용
4. 2×2 ablation study 수행
