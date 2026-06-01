from __future__ import annotations

from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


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


def get_data_loader(df: pd.DataFrame, batch_size: int, shuffle: bool = False) -> DataLoader:
    dataset = RatingDataset(df)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
