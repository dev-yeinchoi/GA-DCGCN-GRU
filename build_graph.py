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

    # 학습 데이터에 등장하는 user/item 수 (train-only)
    num_users_train = int(train_df["user_idx"].max() + 1)
    num_items_train = int(train_df["item_idx"].max() + 1)

    # 전체 매핑을 기준으로 한 user/item 수 (전체 데이터셋 기준)
    try:
        import config
        user_map_path = config.USER_MAPPING_FILE
        item_map_path = config.ITEM_MAPPING_FILE
        if user_map_path.exists():
            df_u = pd.read_csv(user_map_path)
            num_users_all = int(df_u["user_idx"].max() + 1)
        else:
            num_users_all = num_users_train
        if item_map_path.exists():
            df_i = pd.read_csv(item_map_path)
            num_items_all = int(df_i["item_idx"].max() + 1)
        else:
            num_items_all = num_items_train
    except Exception:
        num_users_all = num_users_train
        num_items_all = num_items_train

    user_nodes = torch.tensor(train_df["user_idx"].values, dtype=torch.long)
    item_nodes = torch.tensor(train_df["item_idx"].values, dtype=torch.long) + num_users_all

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
        # train-only counts
        "num_users_train": num_users_train,
        "num_items_train": num_items_train,
        # 전체 매핑 기반 counts
        "num_users_all": num_users_all,
        "num_items_all": num_items_all,
        "num_nodes": int(num_users_all + num_items_all),
    }

    output_path = config.GRAPH_FILE
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graph_data, output_path)
    logger.info("그래프 파일 저장: %s", output_path)
    return graph_data
