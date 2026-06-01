from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import config
from logging_utils import get_logger
from src.training import metrics
from src.utils.checkpoint import load_checkpoint

logger = get_logger(__name__)


def evaluate_model(
    model: nn.Module,
    data_loader,
    train_user_set: set[int] | None = None,
    train_item_set: set[int] | None = None,
    fallback_model: object | None = None,
    device: torch.device | str = config.DEVICE,
) -> dict[str, float | int]:
    """embedding 기반 모델을 평가하고, cold-start user/item에 대해 fallback prediction을 사용합니다."""
    model = model.to(device)
    model.eval()

    all_preds = []
    all_targets = []
    fallback_count = 0
    total_count = 0

    with torch.no_grad():
        for batch in data_loader:
            user_idx = batch["user_idx"].numpy()
            item_idx = batch["item_idx"].numpy()
            ratings = batch["rating"].to(device)

            # embedding 기반 예측
            user_idx_tensor = torch.tensor(user_idx, dtype=torch.long).to(device)
            item_idx_tensor = torch.tensor(item_idx, dtype=torch.long).to(device)
            preds = model.predict(user_idx_tensor, item_idx_tensor).detach().cpu().numpy()

            # cold-start 처리
            if train_user_set is not None and train_item_set is not None and fallback_model is not None:
                is_cold = ~(
                    np.isin(user_idx, list(train_user_set)) & np.isin(item_idx, list(train_item_set))
                )
                if is_cold.any():
                    fallback_preds = fallback_model.predict(user_idx[is_cold], item_idx[is_cold])
                    preds[is_cold] = fallback_preds
                    fallback_count += is_cold.sum()

            total_count += len(user_idx)
            all_preds.append(preds)
            all_targets.append(ratings.detach().cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)

    result = {
        "mse": metrics.mse(y_pred, y_true),
        "rmse": metrics.rmse(y_pred, y_true),
        "mae": metrics.mae(y_pred, y_true),
        "accuracy": metrics.rating_accuracy(y_pred, y_true),
    }

    if total_count > 0:
        fallback_ratio = fallback_count / total_count
        logger.info("Cold-start fallback: %d / %d (%.2f%%)", fallback_count, total_count, fallback_ratio * 100)
        result["fallback_count"] = fallback_count
        result["fallback_ratio"] = fallback_ratio

    return result


def save_baseline_result(record: dict[str, object], output_path: Path | str = config.BASELINE_RESULTS_PATH) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([record])

    if output_path.exists():
        existing = pd.read_csv(output_path)
        df = pd.concat([existing, df], ignore_index=True)

    df.to_csv(output_path, index=False)
    logger.info("평가 결과 저장: %s", output_path)


def load_model_checkpoint(model: nn.Module, checkpoint_path: Path | str, optimizer: nn.Optimizer | None = None, device: torch.device | str = config.DEVICE) -> dict:
    state = load_checkpoint(checkpoint_path, model=model, optimizer=optimizer, device=device)
    logger.info("체크포인트 로드 완료: %s", checkpoint_path)
    return state
