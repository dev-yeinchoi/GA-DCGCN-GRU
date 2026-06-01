from __future__ import annotations

import os
from pathlib import Path

# 프로젝트 루트
PROJECT_ROOT = Path(__file__).resolve().parent

# 데이터 경로
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# 출력 경로
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
RESULTS_DIR = OUTPUTS_DIR / "results"

# 체크포인트 경로
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
BASELINE_CHECKPOINT_DIR = CHECKPOINT_DIR / "baselines"

# 데이터셋 설정
DATASET_CATEGORY = "All_Beauty"
HF_DATASET_NAME = "McAuley-Lab/Amazon-Reviews-2023"
HF_DATASET_CONFIG = "raw_review_All_Beauty"

# 파일 이름
RAW_DATA_FILE = RAW_DATA_DIR / "amazon_reviews_2023_all_beauty.csv"
USER_MAPPING_FILE = PROCESSED_DATA_DIR / "user_mapping.csv"
ITEM_MAPPING_FILE = PROCESSED_DATA_DIR / "item_mapping.csv"
TRAIN_FILE = PROCESSED_DATA_DIR / "train.csv"
VALID_FILE = PROCESSED_DATA_DIR / "valid.csv"
TEST_FILE = PROCESSED_DATA_DIR / "test.csv"
GRAPH_FILE = PROCESSED_DATA_DIR / "graph.pt"
BASELINE_RESULTS_PATH = RESULTS_DIR / "baseline_results.csv"

# 랜덤 시드
RANDOM_SEED = 42

# 데이터 준비 설정
TRAIN_RATIO = 0.7
VALID_RATIO = 0.1
TEST_RATIO = 0.2
MIN_INTERACTION_THRESHOLD = 5
SEQUENCE_LENGTH = 20
RATING_MIN = 1.0
RATING_MAX = 5.0

# 모델 학습 설정
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
DEEP_CROSSING_LAYERS = [256, 128, 64]
DROPOUT = 0.1
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 5

# DCGCN-GRU 강력한 baseline 설정
GCN_LAYERS = 2
GRU_HIDDEN_DIM = 128
GRU_NUM_LAYERS = 1
DCGCNGRU_CHECKPOINT_DIR = CHECKPOINT_DIR / "dcgcngru"
DCGCNGRU_RESULTS_PATH = RESULTS_DIR / "dcgcngru_results.csv"

# GAT 및 제안 모델 설정
GAT_HEADS = 4
GAT_DROPOUT = 0.1
GRAPH_MODEL_CHECKPOINT_DIR = CHECKPOINT_DIR / "graph_models"
GRAPH_MODEL_RESULTS_PATH = RESULTS_DIR / "graph_model_results.csv"
GATE_WEIGHTS_SUMMARY_PATH = RESULTS_DIR / "gate_weights_summary.csv"

# 실행 장치
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" else "cpu"
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"
