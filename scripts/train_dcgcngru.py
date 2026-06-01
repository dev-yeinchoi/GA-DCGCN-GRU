from __future__ import annotations

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datetime import datetime
import pandas as pd
import torch
from torch.nn import MSELoss
from torch.optim import AdamW
from torch.utils.data import DataLoader

import config
from baselines import UserItemMeanBaseline
from logging_utils import get_logger
from seed import set_seed
from src.models.dcgcngru import DCGCNGRU
from src.training.dataset import RatingSequenceDataset
from src.training.evaluator import evaluate_model, save_baseline_result, load_model_checkpoint
from src.training.sequence import build_user_history_map
from src.training.trainer import Trainer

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
    logger.info("DCGCN-GRU 학습 시작")
    set_seed(config.RANDOM_SEED)

    train_df = load_split(config.TRAIN_FILE)
    valid_df = load_split(config.VALID_FILE)
    test_df = load_split(config.TEST_FILE)

    cold_valid = cold_start_ratio(train_df, valid_df)
    cold_test = cold_start_ratio(train_df, test_df)
    logger.info("train_size=%d, valid_size=%d, test_size=%d", len(train_df), len(valid_df), len(test_df))
    logger.info("valid cold-start user=%.4f item=%.4f", cold_valid["user_cold_ratio"], cold_valid["item_cold_ratio"])
    logger.info("test cold-start user=%.4f item=%.4f", cold_test["user_cold_ratio"], cold_test["item_cold_ratio"])

    graph_data = torch.load(config.GRAPH_FILE)
    num_users = len(pd.read_csv(config.USER_MAPPING_FILE))
    num_items = len(pd.read_csv(config.ITEM_MAPPING_FILE))

    train_history_map = build_user_history_map(train_df, config.SEQUENCE_LENGTH)
    train_dataset = RatingSequenceDataset(train_df, num_items, config.SEQUENCE_LENGTH)
    valid_dataset = RatingSequenceDataset(valid_df, num_items, config.SEQUENCE_LENGTH, user_history_map=train_history_map)
    test_dataset = RatingSequenceDataset(test_df, num_items, config.SEQUENCE_LENGTH, user_history_map=train_history_map)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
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

    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    criterion = MSELoss()
    trainer = Trainer(model=model, optimizer=optimizer, criterion=criterion)

    checkpoint_path = Path(config.DCGCNGRU_CHECKPOINT_DIR) / "dcgcngru_best.pt"
    history = trainer.fit(train_loader, valid_loader, config.MAX_EPOCHS, checkpoint_path)
    logger.info("학습 완료: best_epoch=%d, best_valid_rmse=%.6f", trainer.best_epoch, trainer.best_rmse)

    load_model_checkpoint(model, checkpoint_path, device=config.DEVICE)

    train_user_set = set(train_df["user_idx"].unique())
    train_item_set = set(train_df["item_idx"].unique())
    fallback_model = UserItemMeanBaseline()
    fallback_model.fit(train_df)

    warm_df = test_df[test_df["user_idx"].isin(train_user_set) & test_df["item_idx"].isin(train_item_set)]
    warm_start_size = len(warm_df)
    warm_start_ratio = warm_start_size / max(len(test_df), 1)
    logger.info("test_size=%d, warm_start_size=%d, warm_start_ratio=%.4f", len(test_df), warm_start_size, warm_start_ratio)

    full_metrics = evaluate_model(model, test_loader, train_user_set=train_user_set, train_item_set=train_item_set, fallback_model=fallback_model, device=config.DEVICE)

    if warm_start_size > 0:
        warm_dataset = RatingSequenceDataset(warm_df, num_items, config.SEQUENCE_LENGTH, user_history_map=train_history_map)
        warm_loader = DataLoader(warm_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
        warm_metrics = evaluate_model(model, warm_loader, train_user_set=train_user_set, train_item_set=train_item_set, fallback_model=fallback_model, device=config.DEVICE)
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
            "valid_size": len(valid_df),
            "test_size": len(test_df),
            "warm_start_size": warm_start_size,
            "warm_start_ratio": warm_start_ratio,
            "embedding_dim": config.EMBEDDING_DIM,
            "hidden_dim": config.HIDDEN_DIM,
            "batch_size": config.BATCH_SIZE,
            "learning_rate": config.LEARNING_RATE,
            "weight_decay": config.WEIGHT_DECAY,
            "seed": config.RANDOM_SEED,
            "created_at": datetime.utcnow().isoformat(),
        }
        record.update(metrics)
        save_baseline_result(record, output_path=config.DCGCNGRU_RESULTS_PATH)

    logger.info("DCGCN-GRU 학습 및 평가가 완료되었습니다.")


if __name__ == "__main__":
    main()
