from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

from deep_crossing import ResidualBlock
from logging_utils import get_logger

logger = get_logger(__name__)


class DeepCrossingModule(nn.Module):
    """Residual MLP 기반 Deep Crossing 모듈입니다."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers: list[int],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        current_dim = input_dim
        for layer_dim in hidden_layers:
            modules.append(ResidualBlock(current_dim, layer_dim, dropout=dropout))
            current_dim = layer_dim

        self.backbone = nn.Sequential(*modules)
        self.projection = nn.Linear(current_dim, output_dim)
        self.activation = nn.ReLU()
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.backbone:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
        nn.init.xavier_uniform_(self.projection.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.projection(x)
        return self.activation(x)


class DCGCNGRU(nn.Module):
    """DCGCN-GRU strong baseline 모델입니다."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        gcn_layers: int = 2,
        gru_hidden_dim: int = 128,
        gru_num_layers: int = 1,
        sequence_length: int = 20,
        hidden_layers: list[int] | None = None,
        dropout: float = 0.1,
        edge_index: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        hidden_layers = hidden_layers or [256, 128, 64]

        self.num_users = num_users
        self.num_items = num_items
        self.sequence_length = sequence_length
        self.total_nodes = int(num_users + num_items)

        if self.num_users <= 0 or self.num_items <= 0:
            logger.error(
                "Invalid DCGCN-GRU node sizes: num_users=%s, num_items=%s",
                self.num_users,
                self.num_items,
            )
            raise ValueError("num_users와 num_items는 1보다 커야 합니다.")

        self.user_embedding = nn.Embedding(int(num_users), embedding_dim)
        self.item_embedding = nn.Embedding(int(num_items) + 1, embedding_dim, padding_idx=int(num_items))
        self.node_embedding = nn.Embedding(self.total_nodes, embedding_dim)

        self.gcn_layers = nn.ModuleList([GCNConv(embedding_dim, embedding_dim) for _ in range(gcn_layers)])
        self.gru = nn.GRU(embedding_dim, gru_hidden_dim, gru_num_layers, batch_first=True)
        self.sequence_projection = nn.Linear(gru_hidden_dim, embedding_dim)
        self.deep_crossing = DeepCrossingModule(
            input_dim=embedding_dim * 2,
            output_dim=embedding_dim,
            hidden_layers=hidden_layers,
            dropout=dropout,
        )
        self.scoring_layer = nn.Linear(embedding_dim * 4, 1)
        self.edge_index = edge_index
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        nn.init.normal_(self.node_embedding.weight, std=0.01)
        nn.init.xavier_uniform_(self.scoring_layer.weight)

    def _compute_gcn_embeddings(self) -> torch.Tensor:
        if self.edge_index is None:
            raise ValueError("GCN edge_index가 설정되지 않았습니다.")

        x = self.node_embedding.weight
        edge_index = self.edge_index
        if edge_index.device != x.device:
            edge_index = edge_index.to(x.device)

        logger.debug(
            "GCN 입력 디버그: x.shape=%s, edge_index.shape=%s, edge_index.max=%s",
            x.shape,
            edge_index.shape,
            edge_index.max().item() if edge_index.numel() > 0 else None,
        )

        for conv in self.gcn_layers:
            x = conv(x, edge_index)
            x = torch.relu(x)
        return x

    def forward(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
        item_sequence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        node_embeddings = self._compute_gcn_embeddings()
        user_node_idx = user_idx
        item_node_idx = item_idx + self.num_users

        user_gcn = node_embeddings[user_node_idx]
        item_gcn = node_embeddings[item_node_idx]
        gcn_concat = torch.cat([user_gcn, item_gcn], dim=-1)

        if item_sequence is None:
            item_sequence = torch.full(
                (user_idx.size(0), self.sequence_length),
                fill_value=self.num_items,
                dtype=torch.long,
                device=user_idx.device,
            )

        sequence_emb = self.item_embedding(item_sequence)
        _, hidden = self.gru(sequence_emb)
        sequence_vector = self.sequence_projection(hidden[-1])

        deep_vector = self.deep_crossing(gcn_concat)
        fusion_vector = torch.cat([gcn_concat, sequence_vector, deep_vector], dim=-1)

        raw_output = self.scoring_layer(fusion_vector).squeeze(-1)
        sigmoid_output = torch.sigmoid(raw_output)
        return 1.0 + 4.0 * sigmoid_output

    def predict(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
        item_sequence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(user_idx, item_idx, item_sequence)
