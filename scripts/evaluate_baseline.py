from __future__ import annotations

import sys
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가하여 상위 디렉토리 모듈을 import할 수 있게 함
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

import pandas as pd
import torch
from torch.nn import MSELoss
from torch.optim import AdamW

import config
from baselines import GlobalMeanBaseline, MatrixFactorizationRegressor, UserItemMeanBaseline
from deep_crossing import DeepCrossingBaseline
from logging_utils import get_logger
from src.training.dataset import get_data_loader
from src.training.evaluator import evaluate_model, load_model_checkpoint

logger = get_logger(__name__)

MODEL_CHOICES = ["global_mean", "user_item_mean", "mf", "deep_crossing"]


def load_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}")
    return pd.read_csv(path)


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline test 평가 스크립트")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_CHOICES)
    parser.add_argument("--checkpoint", type=str, default="")
    args = parser.parse_args()

    logger.info("Baseline 평가 시작: %s", args.model)
    train_df = load_split(config.TRAIN_FILE)
    test_df = load_split(config.TEST_FILE)

    if args.model in ["global_mean", "user_item_mean"]:
        if args.checkpoint:
            logger.warning("%s 모델은 checkpoint 파일을 사용하지 않습니다. checkpoint 인자는 무시됩니다.", args.model)
        if args.model == "global_mean":
            model = GlobalMeanBaseline()
            model.fit(train_df)
        else:
            model = UserItemMeanBaseline()
            model.fit(train_df)
        metrics = evaluate_simple_model(model, test_df)
    else:
        if not args.checkpoint:
            raise ValueError("mf 또는 deep_crossing 모델은 --checkpoint 경로가 필요합니다.")
        num_users = int(max(train_df["user_idx"].max(), test_df["user_idx"].max()) + 1)
        num_items = int(max(train_df["item_idx"].max(), test_df["item_idx"].max()) + 1)
        model = create_model(args.model, num_users=num_users, num_items=num_items)
        load_model_checkpoint(model, Path(args.checkpoint), device=config.DEVICE)

        # cold-start 처리를 위해 train set의 user/item 정보와 fallback 모델 준비
        train_user_set = set(train_df["user_idx"].unique())
        train_item_set = set(train_df["item_idx"].unique())
        fallback_model = UserItemMeanBaseline()
        fallback_model.fit(train_df)

        metrics = evaluate_model(
            model,
            get_data_loader(test_df, config.BATCH_SIZE, shuffle=False),
            train_user_set=train_user_set,
            train_item_set=train_item_set,
            fallback_model=fallback_model,
            device=config.DEVICE,
        )

    logger.info("최종 평가 지표: %s", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
