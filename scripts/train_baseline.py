from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from datetime import datetime

import pandas as pd
import torch
from torch.optim import AdamW
from torch.nn import MSELoss

import config
from baselines import GlobalMeanBaseline, MatrixFactorizationRegressor, UserItemMeanBaseline
from deep_crossing import DeepCrossingBaseline
from logging_utils import get_logger
from seed import set_seed
from src.training.dataset import get_data_loader
from src.training.evaluator import evaluate_model, evaluate_with_warm_start, save_baseline_result, load_model_checkpoint
from src.training.trainer import Trainer

logger = get_logger(__name__)

MODEL_CHOICES = ["global_mean", "user_item_mean", "mf", "deep_crossing"]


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


def evaluate_simple_model(model, df: pd.DataFrame) -> dict[str, float]:
    user_idx = df["user_idx"].to_numpy()
    item_idx = df["item_idx"].to_numpy()
    preds = model.predict(user_idx, item_idx)
    return {
        "mse": float(((preds - df["rating"].to_numpy()) ** 2).mean()),
        "rmse": float(((preds - df["rating"].to_numpy()) ** 2).mean() ** 0.5),
        "mae": float(abs(preds - df["rating"].to_numpy()).mean()),
        "accuracy": float((preds.clip(1.0, 5.0).round().astype(int) == df["rating"].to_numpy().round().astype(int)).mean()),
    }


def create_model(model_name: str, num_users: int, num_items: int):
    if model_name == "mf":
        return MatrixFactorizationRegressor(num_users, num_items, config.EMBEDDING_DIM)
    if model_name == "deep_crossing":
        return DeepCrossingBaseline(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=config.EMBEDDING_DIM,
            hidden_layers=config.DEEP_CROSSING_LAYERS,
            dropout=config.DROPOUT,
        )
    raise ValueError(f"지원하지 않는 모델입니다: {model_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline rating prediction 학습 스크립트")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_CHOICES)
    args = parser.parse_args()

    set_seed(config.RANDOM_SEED)
    logger.info("Baseline 학습 시작: %s", args.model)

    train_df = load_split(config.TRAIN_FILE)
    valid_df = load_split(config.VALID_FILE)
    test_df = load_split(config.TEST_FILE)

    cold_valid = cold_start_ratio(train_df, valid_df)
    cold_test = cold_start_ratio(train_df, test_df)
    logger.info("valid cold-start user=%.4f item=%.4f", cold_valid["user_cold_ratio"], cold_valid["item_cold_ratio"])
    logger.info("test cold-start user=%.4f item=%.4f", cold_test["user_cold_ratio"], cold_test["item_cold_ratio"])

    result_record = {
        "model_name": args.model,
        "dataset": "Amazon Reviews'23",
        "category": config.DATASET_CATEGORY,
        "train_size": len(train_df),
        "valid_size": len(valid_df),
        "test_size": len(test_df),
        "embedding_dim": config.EMBEDDING_DIM,
        "hidden_dim": config.HIDDEN_DIM,
        "batch_size": config.BATCH_SIZE,
        "learning_rate": config.LEARNING_RATE,
        "weight_decay": config.WEIGHT_DECAY,
        "seed": config.RANDOM_SEED,
        "created_at": datetime.utcnow().isoformat(),
    }

    train_user_set = set(train_df["user_idx"].unique())
    train_item_set = set(train_df["item_idx"].unique())

    if args.model == "global_mean":
        model = GlobalMeanBaseline()
        model.fit(train_df)
        full_metrics, warm_metrics = evaluate_with_warm_start(
            model,
            test_df,
            train_user_set,
            train_item_set,
            fallback_model=None,
            batch_size=config.BATCH_SIZE,
            device=config.DEVICE,
        )
    elif args.model == "user_item_mean":
        model = UserItemMeanBaseline()
        model.fit(train_df)
        full_metrics, warm_metrics = evaluate_with_warm_start(
            model,
            test_df,
            train_user_set,
            train_item_set,
            fallback_model=None,
            batch_size=config.BATCH_SIZE,
            device=config.DEVICE,
        )
    else:
        num_users = int(max(train_df["user_idx"].max(), valid_df["user_idx"].max(), test_df["user_idx"].max()) + 1)
        num_items = int(max(train_df["item_idx"].max(), valid_df["item_idx"].max(), test_df["item_idx"].max()) + 1)
        model = create_model(args.model, num_users=num_users, num_items=num_items)
        train_loader = get_data_loader(train_df, config.BATCH_SIZE, shuffle=True)
        valid_loader = get_data_loader(valid_df, config.BATCH_SIZE, shuffle=False)

        optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
        criterion = MSELoss()
        trainer = Trainer(model=model, optimizer=optimizer, criterion=criterion)

        checkpoint_path = Path(config.BASELINE_CHECKPOINT_DIR) / f"{args.model}_best.pt"
        trainer.fit(train_loader, valid_loader, config.MAX_EPOCHS, checkpoint_path)

        load_model_checkpoint(model, checkpoint_path, device=config.DEVICE)

        # cold-start 처리를 위해 train set의 user/item 정보와 fallback 모델 준비
        fallback_model = UserItemMeanBaseline()
        fallback_model.fit(train_df)

        full_metrics, warm_metrics = evaluate_with_warm_start(
            model,
            test_df,
            train_user_set,
            train_item_set,
            fallback_model=fallback_model,
            batch_size=config.BATCH_SIZE,
            device=config.DEVICE,
        )

    for eval_scope, metrics in [("full", full_metrics), ("warm_start", warm_metrics)]:
        logger.info("평가 결과 (%s): %s", eval_scope, metrics)
        result_record.update(metrics)
        result_record["eval_scope"] = eval_scope
        save_baseline_result(result_record)

    logger.info("Baseline 학습 및 평가가 완료되었습니다.")


if __name__ == "__main__":
    main()
