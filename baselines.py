from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class GlobalMeanBaseline:
    """모든 예측을 학습 데이터 전체 평균으로 수행하는 baseline입니다."""

    def __init__(self) -> None:
        self.global_mean = 0.0

    def fit(self, train_df: pd.DataFrame) -> None:
        self.global_mean = float(train_df["rating"].mean())

    def predict(self, user_idx: Any, item_idx: Any = None) -> np.ndarray:
        user_idx = np.asarray(user_idx)
        return np.full(len(user_idx), self.global_mean, dtype=np.float32)


class UserItemMeanBaseline:
    """user mean, item mean, global mean fallback을 적용하는 baseline입니다."""

    def __init__(self) -> None:
        self.global_mean = 0.0
        self.user_mean: dict[int, float] = {}
        self.item_mean: dict[int, float] = {}

    def fit(self, train_df: pd.DataFrame) -> None:
        self.global_mean = float(train_df["rating"].mean())
        self.user_mean = train_df.groupby("user_idx")["rating"].mean().to_dict()
        self.item_mean = train_df.groupby("item_idx")["rating"].mean().to_dict()

    def predict(self, user_idx: Any, item_idx: Any) -> np.ndarray:
        user_idx = np.asarray(user_idx)
        item_idx = np.asarray(item_idx)
        preds = np.full(shape=user_idx.shape, fill_value=self.global_mean, dtype=np.float32)

        for idx, (u, i) in enumerate(zip(user_idx, item_idx)):
            if int(u) in self.user_mean:
                preds[idx] = float(self.user_mean[int(u)])
            elif int(i) in self.item_mean:
                preds[idx] = float(self.item_mean[int(i)])
        return preds


class MatrixFactorizationRegressor(nn.Module):
    """사용자 및 아이템 임베딩 기반으로 평점을 예측합니다."""

    def __init__(self, num_users: int, num_items: int, embedding_dim: int) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        user_vec = self.user_embedding(user_idx)
        item_vec = self.item_embedding(item_idx)
        interaction = (user_vec * item_vec).sum(dim=-1)
        bias = self.user_bias(user_idx).squeeze(-1) + self.item_bias(item_idx).squeeze(-1)
        raw_output = interaction + bias + self.global_bias
        sigmoid_output = torch.sigmoid(raw_output)
        return 1.0 + 4.0 * sigmoid_output

    def predict(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        return self.forward(user_idx, item_idx)
