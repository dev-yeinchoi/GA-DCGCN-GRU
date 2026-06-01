from __future__ import annotations

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from baselines import UserItemMeanBaseline
from logging_utils import get_logger
from src.models.dcgcngru import DCGCNGRU
from src.training.dataset import RatingSequenceDataset
from src.training.evaluator import evaluate_model, save_baseline_result, load_model_checkpoint
from src.training.sequence import build_user_history_map

logger = get_logger(__name__)


def load_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}")
    return pd.read_csv(path)


def cold_start_ratio(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> dict[str, float]:
    train_users = set(train_df["user_idx"].unique())
    train_items = set(train_df["item_idx"].unique())
    eval_users = set(eval_df["user_idx"].unique())
    eval_items = set(eval_df["item_idx"].unique())
    cold_users = eval_users - train_users
    cold_items = eval_items - train_items
    return {
        "user_cold_ratio": len(cold_users) / max(len(eval_users), 1),
        "item_cold_ratio": len(cold_items) / max(len(eval_items), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DCGCN-GRU checkpoint 기반 평가")
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    train_df = load_split(config.TRAIN_FILE)
    test_df = load_split(config.TEST_FILE)
    graph_data = torch.load(config.GRAPH_FILE)

    num_users = len(pd.read_csv(config.USER_MAPPING_FILE))
    num_items = len(pd.read_csv(config.ITEM_MAPPING_FILE))
    train_history_map = build_user_history_map(train_df, config.SEQUENCE_LENGTH)

    test_dataset = RatingSequenceDataset(test_df, num_items, config.SEQUENCE_LENGTH, user_history_map=train_history_map)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    model = DCGCNGRU(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=config.EMBEDDING_DIM,
        gcn_layers=config.GCN_LAYERS,
        gru_hidden_dim=config.GRU_HIDDEN_DIM,
        gru_num_layers=config.GRU_NUM_LAYERS,
        sequence_length=config.SEQUENCE_LENGTH,
        hidden_layers=config.DEEP_CROSSING_LAYERS,
        dropout=config.DROPOUT,
        edge_index=graph_data["edge_index"],
    )

    state = load_model_checkpoint(model, args.checkpoint, device=config.DEVICE)
    best_valid_rmse = state.get("valid_rmse")
    if best_valid_rmse is not None:
        logger.info("체크포인트 valid_rmse=%s", best_valid_rmse)

    train_user_set = set(train_df["user_idx"].unique())
    train_item_set = set(train_df["item_idx"].unique())
    fallback_model = UserItemMeanBaseline()
    fallback_model.fit(train_df)

    full_metrics = evaluate_model(
        model,
        test_loader,
        train_user_set=train_user_set,
        train_item_set=train_item_set,
        fallback_model=fallback_model,
        device=config.DEVICE,
    )

    warm_df = test_df[test_df["user_idx"].isin(train_user_set) & test_df["item_idx"].isin(train_item_set)]
    warm_start_size = len(warm_df)
    warm_start_ratio = warm_start_size / max(len(test_df), 1)
    logger.info("test_size=%d, warm_start_size=%d, warm_start_ratio=%.4f", len(test_df), warm_start_size, warm_start_ratio)

    if warm_start_size > 0:
        warm_dataset = RatingSequenceDataset(warm_df, num_items, config.SEQUENCE_LENGTH, user_history_map=train_history_map)
        warm_loader = DataLoader(warm_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
        warm_metrics = evaluate_model(
            model,
            warm_loader,
            train_user_set=train_user_set,
            train_item_set=train_item_set,
            fallback_model=fallback_model,
            device=config.DEVICE,
        )
    else:
        logger.warning("Warm-start sample이 없습니다. 가능한 만큼 평가합니다.")
        warm_metrics = {
            "mse": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "accuracy": float("nan"),
            "fallback_count": 0,
            "fallback_ratio": 0.0,
        }

    for eval_scope, metrics in [("full", full_metrics), ("warm_start", warm_metrics)]:
        record = {
            "model_name": "dcgcngru",
            "eval_scope": eval_scope,
            "dataset": "Amazon Reviews'23",
            "category": config.DATASET_CATEGORY,
            "train_size": len(train_df),
            "test_size": len(test_df),
            "warm_start_size": warm_start_size,
            "warm_start_ratio": warm_start_ratio,
            "seed": config.RANDOM_SEED,
        }
        record.update(metrics)
        save_baseline_result(record, output_path=config.DCGCNGRU_RESULTS_PATH)
        logger.info("평가 결과 (%s): %s", eval_scope, metrics)

    logger.info("DCGCN-GRU 재평가가 완료되었습니다.")


if __name__ == "__main__":
    main()
