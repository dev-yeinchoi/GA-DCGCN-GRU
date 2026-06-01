from __future__ import annotations

from datetime import datetime
from pathlib import Path
import argparse
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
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
from src.training.evaluator import evaluate_with_warm_start, save_result, load_model_checkpoint
from src.training.sequence import build_user_history_map
from src.training.trainer import Trainer

logger = get_logger(__name__)

MODEL_CONFIGS = {
    "dcgcngru": {"graph_encoder_type": "gcn", "fusion_type": "concat"},
    "dcgcngru_gate": {"graph_encoder_type": "gcn", "fusion_type": "gated"},
    "dagcngru": {"graph_encoder_type": "gat", "fusion_type": "concat"},
    "ga_dcgcngru": {"graph_encoder_type": "gat", "fusion_type": "gated"},
}


def load_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}")
    return pd.read_csv(path)


def summarize_gate_weights(weights: list[torch.Tensor] | list[np.ndarray]) -> dict[str, float]:
    if not weights:
        return {
            "gate_weight_count": 0,
            "gate_weight_mean_0": float("nan"),
            "gate_weight_mean_1": float("nan"),
            "gate_weight_mean_2": float("nan"),
            "gate_weight_std_0": float("nan"),
            "gate_weight_std_1": float("nan"),
            "gate_weight_std_2": float("nan"),
        }

    weights_np = [w if isinstance(w, np.ndarray) else w.detach().cpu().numpy() for w in weights]
    data = np.concatenate(weights_np, axis=0)
    mean = data.mean(axis=0)
    std = data.std(axis=0)
    return {
        "gate_weight_count": int(data.shape[0]),
        "gate_weight_mean_0": float(mean[0]),
        "gate_weight_mean_1": float(mean[1]),
        "gate_weight_mean_2": float(mean[2]),
        "gate_weight_std_0": float(std[0]),
        "gate_weight_std_1": float(std[1]),
        "gate_weight_std_2": float(std[2]),
    }


def save_gate_weights_summary(
    model_name: str,
    eval_scope: str,
    summary: dict[str, float],
    checkpoint_path: Path,
) -> None:
    record = {
        "model_name": model_name,
        "eval_scope": eval_scope,
        "checkpoint_path": str(checkpoint_path),
        "dataset": "Amazon Reviews'23",
        "category": config.DATASET_CATEGORY,
        "created_at": datetime.utcnow().isoformat(),
    }
    record.update(summary)
    save_result(record, output_path=config.GATE_WEIGHTS_SUMMARY_PATH)


def build_model(
    model_name: str,
    num_users: int,
    num_items: int,
    edge_index: torch.Tensor,
) -> DCGCNGRU:
    config_args = MODEL_CONFIGS[model_name]
    return DCGCNGRU(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=config.EMBEDDING_DIM,
        gcn_layers=config.GCN_LAYERS,
        gru_hidden_dim=config.GRU_HIDDEN_DIM,
        gru_num_layers=config.GRU_NUM_LAYERS,
        sequence_length=config.SEQUENCE_LENGTH,
        hidden_layers=config.DEEP_CROSSING_LAYERS,
        dropout=config.DROPOUT,
        graph_encoder_type=config_args["graph_encoder_type"],
        fusion_type=config_args["fusion_type"],
        gat_heads=config.GAT_HEADS,
        gat_dropout=config.GAT_DROPOUT,
        edge_index=edge_index,
    )


def get_checkpoint_path(model_name: str) -> Path:
    return Path(config.GRAPH_MODEL_CHECKPOINT_DIR) / f"{model_name}_best.pt"


def build_result_record(
    model_name: str,
    eval_scope: str,
    metrics: dict[str, float | int],
    checkpoint_path: Path,
) -> dict[str, object]:
    record = {
        "model_name": model_name,
        "eval_scope": eval_scope,
        "dataset": "Amazon Reviews'23",
        "category": config.DATASET_CATEGORY,
        "train_size": None,
        "valid_size": None,
        "test_size": None,
        "warm_start_size": metrics.get("warm_start_size"),
        "warm_start_ratio": metrics.get("warm_start_ratio"),
        "graph_encoder_type": MODEL_CONFIGS[model_name]["graph_encoder_type"],
        "fusion_type": MODEL_CONFIGS[model_name]["fusion_type"],
        "gat_heads": config.GAT_HEADS,
        "gat_dropout": config.GAT_DROPOUT,
        "checkpoint_path": str(checkpoint_path),
        "seed": config.RANDOM_SEED,
        "created_at": datetime.utcnow().isoformat(),
    }
    record.update(metrics)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Graph 모델 학습 및 평가")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_CONFIGS),
        help="사용할 그래프 모델 이름",
    )
    args = parser.parse_args()

    if args.model not in MODEL_CONFIGS:
        raise ValueError(f"알 수 없는 모델 이름입니다: {args.model}")

    logger.info("그래프 모델 학습 시작: %s", args.model)
    set_seed(config.RANDOM_SEED)

    train_df = load_split(config.TRAIN_FILE)
    valid_df = load_split(config.VALID_FILE)
    test_df = load_split(config.TEST_FILE)
    graph_data = torch.load(config.GRAPH_FILE)
    num_users = len(pd.read_csv(config.USER_MAPPING_FILE))
    num_items = len(pd.read_csv(config.ITEM_MAPPING_FILE))

    train_history_map = build_user_history_map(train_df, config.SEQUENCE_LENGTH)
    train_dataset = RatingSequenceDataset(train_df, num_items, config.SEQUENCE_LENGTH)
    valid_dataset = RatingSequenceDataset(valid_df, num_items, config.SEQUENCE_LENGTH, user_history_map=train_history_map)
    test_dataset = RatingSequenceDataset(test_df, num_items, config.SEQUENCE_LENGTH, user_history_map=train_history_map)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    model = build_model(args.model, num_users, num_items, graph_data["edge_index"])
    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    criterion = MSELoss()
    trainer = Trainer(model=model, optimizer=optimizer, criterion=criterion)

    checkpoint_path = get_checkpoint_path(args.model)
    trainer.fit(train_loader, valid_loader, config.MAX_EPOCHS, checkpoint_path)
    logger.info("학습 완료: best_epoch=%d, best_valid_rmse=%.6f", trainer.best_epoch, trainer.best_rmse)

    load_model_checkpoint(model, checkpoint_path, device=config.DEVICE)

    train_user_set = set(train_df["user_idx"].unique())
    train_item_set = set(train_df["item_idx"].unique())
    fallback_model = UserItemMeanBaseline()
    fallback_model.fit(train_df)

    collect_gate_weights = MODEL_CONFIGS[args.model]["fusion_type"] == "gated"
    collect_attention_weights = MODEL_CONFIGS[args.model]["graph_encoder_type"] == "gat"
    return_aux = collect_gate_weights or collect_attention_weights

    if return_aux:
        full_metrics, warm_metrics, aux = evaluate_with_warm_start(
            model,
            test_df,
            train_user_set=train_user_set,
            train_item_set=train_item_set,
            fallback_model=fallback_model,
            batch_size=config.BATCH_SIZE,
            device=config.DEVICE,
            collect_gate_weights=collect_gate_weights,
            collect_attention_weights=collect_attention_weights,
            return_aux=True,
        )
    else:
        full_metrics, warm_metrics = evaluate_with_warm_start(
            model,
            test_df,
            train_user_set=train_user_set,
            train_item_set=train_item_set,
            fallback_model=fallback_model,
            batch_size=config.BATCH_SIZE,
            device=config.DEVICE,
            collect_gate_weights=False,
            collect_attention_weights=False,
            return_aux=False,
        )
        aux = {"full": {"gate_weights": [], "attention_weights": []}, "warm": {"gate_weights": [], "attention_weights": []}}

    for eval_scope, metrics in [("full", full_metrics), ("warm_start", warm_metrics)]:
        record = build_result_record(args.model, eval_scope, metrics, checkpoint_path)
        record["train_size"] = len(train_df)
        record["valid_size"] = len(valid_df)
        record["test_size"] = len(test_df)
        save_result(record, output_path=config.GRAPH_MODEL_RESULTS_PATH)

    if collect_gate_weights:
        for eval_scope in ("full", "warm"):
            summary = summarize_gate_weights(aux[eval_scope]["gate_weights"])
            save_gate_weights_summary(args.model, eval_scope, summary, checkpoint_path)

    logger.info("%s 학습 및 평가가 완료되었습니다.", args.model)


if __name__ == "__main__":
    main()
