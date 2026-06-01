from __future__ import annotations

from typing import Dict, List

import pandas as pd
import torch


def pad_sequence(sequence: list[int], sequence_length: int, pad_idx: int) -> torch.Tensor:
    padded_sequence = [pad_idx] * max(0, sequence_length - len(sequence)) + sequence[-sequence_length:]
    return torch.tensor(padded_sequence, dtype=torch.long)


def build_train_sequence_tensor(train_df: pd.DataFrame, sequence_length: int, pad_idx: int) -> torch.Tensor:
    """학습 데이터에서 각 샘플에 대한 이전 item 시퀀스를 생성합니다."""
    if train_df.empty:
        return torch.empty((0, sequence_length), dtype=torch.long)

    sequences: list[torch.Tensor] = []
    user_histories: dict[int, list[int]] = {}

    for record in train_df.itertuples(index=False):
        user_idx = int(record.user_idx)
        item_idx = int(record.item_idx)
        history = user_histories.get(user_idx, [])
        sequences.append(pad_sequence(history, sequence_length, pad_idx))
        user_histories.setdefault(user_idx, []).append(item_idx)

    return torch.stack(sequences)


def build_user_history_map(train_df: pd.DataFrame, sequence_length: int) -> dict[int, list[int]]:
    """훈련 데이터를 기반으로 사용자별 최근 item sequence 맵을 생성합니다."""
    history_map: dict[int, list[int]] = {}
    for record in train_df.itertuples(index=False):
        user_idx = int(record.user_idx)
        item_idx = int(record.item_idx)
        history_map.setdefault(user_idx, []).append(item_idx)

    for user_idx, history in history_map.items():
        history_map[user_idx] = history[-sequence_length:]

    return history_map
