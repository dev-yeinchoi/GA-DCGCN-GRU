from __future__ import annotations

from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.training.sequence import build_train_sequence_tensor, build_user_history_map


class RatingDataset(Dataset):
    """평점 예측을 위한 사용자-아이템 데이터셋입니다."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.user_idx = torch.tensor(df["user_idx"].values, dtype=torch.long)
        self.item_idx = torch.tensor(df["item_idx"].values, dtype=torch.long)
        self.rating = torch.tensor(df["rating"].values, dtype=torch.float)
        self.timestamp = torch.tensor(df["timestamp"].values, dtype=torch.float) if "timestamp" in df.columns else None

    def __len__(self) -> int:
        return self.user_idx.size(0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = {
            "user_idx": self.user_idx[index],
            "item_idx": self.item_idx[index],
            "rating": self.rating[index],
        }
        if self.timestamp is not None:
            sample["timestamp"] = self.timestamp[index]
        return sample


class RatingSequenceDataset(Dataset):
    """사용자별 item sequence를 포함하는 학습/평가 데이터셋입니다."""

    def __init__(
        self,
        df: pd.DataFrame,
        num_items: int,
        sequence_length: int,
        user_history_map: dict[int, list[int]] | None = None,
    ) -> None:
        self.user_idx = torch.tensor(df["user_idx"].values, dtype=torch.long)
        self.item_idx = torch.tensor(df["item_idx"].values, dtype=torch.long)
        self.rating = torch.tensor(df["rating"].values, dtype=torch.float)
        self.sequence_length = sequence_length
        self.pad_idx = num_items

        if user_history_map is None:
            self.item_sequence = build_train_sequence_tensor(df, sequence_length, self.pad_idx)
        else:
            self.item_sequence = self._build_sequence_from_history(df, user_history_map, sequence_length, self.pad_idx)

    def __len__(self) -> int:
        return self.user_idx.size(0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "user_idx": self.user_idx[index],
            "item_idx": self.item_idx[index],
            "rating": self.rating[index],
            "item_sequence": self.item_sequence[index],
        }

    @staticmethod
    def _build_sequence_from_history(
        df: pd.DataFrame,
        user_history_map: dict[int, list[int]],
        sequence_length: int,
        pad_idx: int,
    ) -> torch.Tensor:
        sequences = []
        for user_idx in df["user_idx"].astype(int).tolist():
            history = user_history_map.get(user_idx, [])
            padded = [pad_idx] * max(0, sequence_length - len(history)) + history[-sequence_length:]
            sequences.append(padded)
        if sequences:
            return torch.tensor(sequences, dtype=torch.long)
        return torch.empty((0, sequence_length), dtype=torch.long)


def get_data_loader(df: pd.DataFrame, batch_size: int, shuffle: bool = False) -> DataLoader:
    dataset = RatingDataset(df)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
