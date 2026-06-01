from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Residual MLP 블록을 구성합니다."""

    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        x = self.linear(x)
        x = self.activation(x)
        x = self.dropout(x)
        return x + residual


class DeepCrossingBaseline(nn.Module):
    """사용자, 아이템 임베딩을 결합한 Residual MLP 기반 평점 회귀 모델입니다."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        hidden_layers: Sequence[int],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        modules: list[nn.Module] = []
        input_dim = embedding_dim * 2
        for layer_dim in hidden_layers:
            modules.append(ResidualBlock(input_dim, layer_dim, dropout=dropout))
            input_dim = layer_dim

        self.backbone = nn.Sequential(*modules)
        self.output_layer = nn.Linear(input_dim, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        for module in self.backbone:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
        nn.init.xavier_uniform_(self.output_layer.weight)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        user_vec = self.user_embedding(user_idx)
        item_vec = self.item_embedding(item_idx)
        x = torch.cat([user_vec, item_vec], dim=-1)
        x = self.backbone(x)
        raw_output = self.output_layer(x).squeeze(-1)
        sigmoid_output = torch.sigmoid(raw_output)
        return 1.0 + 4.0 * sigmoid_output

    def predict(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        return self.forward(user_idx, item_idx)
