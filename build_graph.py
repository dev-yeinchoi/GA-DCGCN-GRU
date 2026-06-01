from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

import config
from logging_utils import get_logger

logger = get_logger(__name__)


def build_train_graph(train_df: pd.DataFrame) -> dict:
    """학습 데이터에서 user-item bipartite graph를 생성합니다."""
    if train_df.empty:
        raise ValueError("그래프를 생성할 학습 데이터가 없습니다.")

    num_users = int(train_df["user_idx"].max() + 1)
    num_items = int(train_df["item_idx"].max() + 1)

    user_nodes = torch.tensor(train_df["user_idx"].values, dtype=torch.long)
    item_nodes = torch.tensor(train_df["item_idx"].values, dtype=torch.long) + num_users

    edge_index = torch.cat(
        [
            torch.stack([user_nodes, item_nodes], dim=0),
            torch.stack([item_nodes, user_nodes], dim=0),
        ],
        dim=1,
    )

    edge_attr = torch.tensor(train_df["rating"].values, dtype=torch.float)
    edge_attr = torch.cat([edge_attr, edge_attr], dim=0)

    graph_data = {
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "num_users": num_users,
        "num_items": num_items,
    }

    output_path = config.GRAPH_FILE
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graph_data, output_path)
    logger.info("그래프 파일 저장: %s", output_path)
    return graph_data
