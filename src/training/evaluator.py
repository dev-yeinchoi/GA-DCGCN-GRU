from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import config
from logging_utils import get_logger
from src.training import metrics
from src.training.dataset import get_data_loader
from src.utils.checkpoint import load_checkpoint

logger = get_logger(__name__)


def evaluate_model(
    model: object,
    data_loader,
    train_user_set: set[int] | None = None,
    train_item_set: set[int] | None = None,
    fallback_model: object | None = None,
    device: torch.device | str = config.DEVICE,
    collect_gate_weights: bool = False,
    collect_attention_weights: bool = False,
    return_aux: bool = False,
) -> dict[str, float | int] | tuple[dict[str, float | int], dict[str, list[np.ndarray]]]:
    """모델을 평가합니다.

    - `torch.nn.Module` 계열 모델은 device로 이동시켜 batch 단위로 텐서 입력을 사용합니다.
    - 간단한 baseline(예: GlobalMeanBaseline, UserItemMeanBaseline)인 경우 numpy 입력으로 `predict(user_idx, item_idx)`를 호출합니다.
    """

    is_torch_model = isinstance(model, nn.Module)

    all_preds = []
    all_targets = []
    fallback_count = 0
    total_count = 0
    aux: dict[str, list[np.ndarray]] = {
        "gate_weights": [],
        "attention_weights": [],
    }

    if is_torch_model:
        model = model.to(device)
        model.eval()
        with torch.no_grad():
            for batch in data_loader:
                user_idx = batch["user_idx"].numpy()
                item_idx = batch["item_idx"].numpy()
                ratings = batch["rating"].to(device)
                item_sequence = batch.get("item_sequence", None)

                user_idx_tensor = torch.tensor(user_idx, dtype=torch.long).to(device)
                item_idx_tensor = torch.tensor(item_idx, dtype=torch.long).to(device)
                if item_sequence is not None:
                    item_sequence = item_sequence.to(device)

                try:
                    preds_result = model.predict(
                        user_idx_tensor,
                        item_idx_tensor,
                        item_sequence=item_sequence,
                        return_gate_weights=collect_gate_weights,
                        return_attention_weights=collect_attention_weights,
                    )
                except TypeError:
                    preds_result = model.predict(user_idx_tensor, item_idx_tensor)

                if isinstance(preds_result, tuple):
                    preds_tensor, extra = preds_result
                    if collect_gate_weights and extra is not None and "gate_weights" in extra and extra["gate_weights"] is not None:
                        aux["gate_weights"].append(extra["gate_weights"].detach().cpu().numpy())
                    if collect_attention_weights and extra is not None and "attention_weights" in extra and extra["attention_weights"] is not None:
                        aux["attention_weights"].append(extra["attention_weights"].detach().cpu().numpy())
                else:
                    preds_tensor = preds_result

                preds = preds_tensor.detach().cpu().numpy()

                if train_user_set is not None and train_item_set is not None and fallback_model is not None:
                    is_cold = ~(
                        np.isin(user_idx, list(train_user_set)) & np.isin(item_idx, list(train_item_set))
                    )
                    if is_cold.any():
                        fallback_preds = fallback_model.predict(user_idx[is_cold], item_idx[is_cold])
                        preds[is_cold] = fallback_preds
                        fallback_count += int(is_cold.sum())

                total_count += len(user_idx)
                all_preds.append(preds)
                all_targets.append(ratings.detach().cpu().numpy())
    else:
        # simple baseline: use numpy inputs and fallback if needed
        for batch in data_loader:
            user_idx = batch["user_idx"].numpy()
            item_idx = batch["item_idx"].numpy()
            ratings = batch["rating"].numpy()

            preds = model.predict(user_idx, item_idx)

            if train_user_set is not None and train_item_set is not None and fallback_model is not None:
                is_cold = ~(
                    np.isin(user_idx, list(train_user_set)) & np.isin(item_idx, list(train_item_set))
                )
                if is_cold.any():
                    fallback_preds = fallback_model.predict(user_idx[is_cold], item_idx[is_cold])
                    preds[is_cold] = fallback_preds
                    fallback_count += int(is_cold.sum())

            total_count += len(user_idx)
            all_preds.append(preds)
            all_targets.append(ratings)

    y_pred = np.concatenate(all_preds) if all_preds else np.array([])
    y_true = np.concatenate(all_targets) if all_targets else np.array([])

    result = {
        "mse": metrics.mse(y_pred, y_true),
        "rmse": metrics.rmse(y_pred, y_true),
        "mae": metrics.mae(y_pred, y_true),
        "accuracy": metrics.rating_accuracy(y_pred, y_true),
        "fallback_count": fallback_count,
        "fallback_ratio": float(fallback_count / total_count) if total_count > 0 else 0.0,
    }

    if total_count > 0:
        logger.info("Cold-start fallback: %d / %d (%.2f%%)", fallback_count, total_count, result["fallback_ratio"] * 100)

    if return_aux:
        return result, aux
    return result


def evaluate_with_warm_start(
    model: object,
    df: pd.DataFrame,
    train_user_set: set[int],
    train_item_set: set[int],
    fallback_model: object | None = None,
    batch_size: int = config.BATCH_SIZE,
    device: torch.device | str = config.DEVICE,
    collect_gate_weights: bool = False,
    collect_attention_weights: bool = False,
    return_aux: bool = False,
) -> tuple[dict[str, float | int], dict[str, float | int]] | tuple[dict[str, float | int], dict[str, float | int], dict[str, list[np.ndarray]]]:
    """full test와 warm-start subset을 모두 평가합니다."""
    full_eval = evaluate_model(
        model,
        get_data_loader(df, batch_size, shuffle=False),
        train_user_set=train_user_set,
        train_item_set=train_item_set,
        fallback_model=fallback_model,
        device=device,
        collect_gate_weights=collect_gate_weights,
        collect_attention_weights=collect_attention_weights,
        return_aux=return_aux,
    )

    warm_df = df[df["user_idx"].isin(train_user_set) & df["item_idx"].isin(train_item_set)]
    warm_start_size = len(warm_df)
    warm_start_ratio = warm_start_size / max(len(df), 1)

    if warm_start_size == 0:
        logger.warning("Warm-start sample이 없습니다. 가능한 만큼 평가합니다.")
        warm_result = {
            "mse": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "accuracy": float("nan"),
            "fallback_count": 0,
            "fallback_ratio": 0.0,
        }
        warm_aux: dict[str, list[np.ndarray]] = {"gate_weights": [], "attention_weights": []}
    else:
        warm_eval = evaluate_model(
            model,
            get_data_loader(warm_df, batch_size, shuffle=False),
            train_user_set=train_user_set,
            train_item_set=train_item_set,
            fallback_model=fallback_model,
            device=device,
            collect_gate_weights=collect_gate_weights,
            collect_attention_weights=collect_attention_weights,
            return_aux=return_aux,
        )
        if return_aux:
            warm_result, warm_aux = warm_eval
        else:
            warm_result = warm_eval
            warm_aux = {"gate_weights": [], "attention_weights": []}

    if return_aux:
        full_result, full_aux = full_eval
    else:
        full_result = full_eval
        full_aux = {"gate_weights": [], "attention_weights": []}

    full_result["warm_start_size"] = warm_start_size
    full_result["warm_start_ratio"] = warm_start_ratio
    warm_result["warm_start_size"] = warm_start_size
    warm_result["warm_start_ratio"] = warm_start_ratio

    logger.info(
        "Warm-start subset: %d / %d (%.2f%%)",
        warm_start_size,
        len(df),
        warm_start_ratio * 100,
    )

    if return_aux:
        return full_result, warm_result, {"full": full_aux, "warm": warm_aux}
    return full_result, warm_result

    logger.info(
        "Warm-start subset: %d / %d (%.2f%%)",
        warm_start_size,
        len(df),
        warm_start_ratio * 100,
    )
    return full_result, warm_result


def save_baseline_result(record: dict[str, object], output_path: Path | str = config.BASELINE_RESULTS_PATH) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([record])

    if output_path.exists():
        existing = pd.read_csv(output_path)
        df = pd.concat([existing, df], ignore_index=True)

    df.to_csv(output_path, index=False)
    logger.info("평가 결과 저장: %s", output_path)


def save_result(record: dict[str, object], output_path: Path | str) -> None:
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
