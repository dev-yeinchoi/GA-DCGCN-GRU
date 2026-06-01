from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, GCNConv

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
    """DCGCN-GRU 기반 그래프 추천 모델입니다."""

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
        graph_encoder_type: str = "gcn",
        fusion_type: str = "concat",
        hidden_dim: int | None = None,
        gat_heads: int = 4,
        gat_dropout: float = 0.1,
        edge_index: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        hidden_layers = hidden_layers or [256, 128, 64]

        self.num_users = num_users
        self.num_items = num_items
        self.sequence_length = sequence_length
        self.total_nodes = int(num_users + num_items)
        self.graph_encoder_type = graph_encoder_type
        self.fusion_type = fusion_type
        self.hidden_dim = hidden_dim or embedding_dim
        self.gat_heads = gat_heads
        self.gat_dropout = gat_dropout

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

        if self.graph_encoder_type == "gcn":
            self.graph_layers = nn.ModuleList([GCNConv(embedding_dim, embedding_dim) for _ in range(gcn_layers)])
            self.gat_projections = None
        elif self.graph_encoder_type == "gat":
            self.graph_layers = nn.ModuleList(
                [
                    GATConv(
                        embedding_dim,
                        embedding_dim,
                        heads=self.gat_heads,
                        concat=True,
                        dropout=self.gat_dropout,
                    )
                    for _ in range(gcn_layers)
                ]
            )
            self.gat_projections = nn.ModuleList(
                [nn.Linear(embedding_dim * self.gat_heads, embedding_dim) for _ in range(gcn_layers)]
            )
        else:
            raise ValueError(f"지원하지 않는 graph_encoder_type입니다: {self.graph_encoder_type}")

        self.gru = nn.GRU(embedding_dim, gru_hidden_dim, gru_num_layers, batch_first=True)
        self.sequence_projection = nn.Linear(gru_hidden_dim, embedding_dim)
        self.deep_crossing = DeepCrossingModule(
            input_dim=embedding_dim * 2,
            output_dim=embedding_dim,
            hidden_layers=hidden_layers,
            dropout=dropout,
        )

        if self.fusion_type == "gated":
            self.graph_project = nn.Linear(embedding_dim * 2, self.hidden_dim)
            self.gru_project = nn.Linear(embedding_dim, self.hidden_dim)
            self.deep_project = nn.Linear(embedding_dim, self.hidden_dim)
            self.gate_layer = nn.Linear(self.hidden_dim * 3, 3)
            self.scoring_layer = nn.Linear(self.hidden_dim, 1)
        elif self.fusion_type == "concat":
            self.gate_layer = None
            self.graph_project = None
            self.gru_project = None
            self.deep_project = None
            self.scoring_layer = nn.Linear(embedding_dim * 4, 1)
        else:
            raise ValueError(f"지원하지 않는 fusion_type입니다: {self.fusion_type}")

        self.edge_index = edge_index
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        nn.init.normal_(self.node_embedding.weight, std=0.01)
        nn.init.xavier_uniform_(self.scoring_layer.weight)
        if self.fusion_type == "gated":
            nn.init.xavier_uniform_(self.graph_project.weight)
            nn.init.xavier_uniform_(self.gru_project.weight)
            nn.init.xavier_uniform_(self.deep_project.weight)
            nn.init.xavier_uniform_(self.gate_layer.weight)

    def _compute_graph_embeddings(
        self,
        return_attention_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | torch.Tensor:
        if self.edge_index is None:
            raise ValueError("GCN/GAT edge_index가 설정되지 않았습니다.")

        x = self.node_embedding.weight
        edge_index = self.edge_index
        if edge_index.device != x.device:
            edge_index = edge_index.to(x.device)

        logger.debug(
            "Graph encoder 입력 디버그: x.shape=%s, edge_index.shape=%s, edge_index.max=%s",
            x.shape,
            edge_index.shape,
            edge_index.max().item() if edge_index.numel() > 0 else None,
        )

        attention_weights = None
        for idx, conv in enumerate(self.graph_layers):
            if self.graph_encoder_type == "gat":
                if return_attention_weights:
                    x, (edge_index_out, alpha) = conv(x, edge_index, return_attention_weights=True)
                    attention_weights = alpha
                else:
                    x = conv(x, edge_index)
                x = self.gat_projections[idx](x)
            else:
                x = conv(x, edge_index)
            x = torch.relu(x)

        if return_attention_weights:
            return x, attention_weights
        return x

    def _fuse_vectors(
        self,
        graph_vector: torch.Tensor,
        sequence_vector: torch.Tensor,
        deep_vector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.fusion_type == "concat":
            fusion_vector = torch.cat([graph_vector, sequence_vector, deep_vector], dim=-1)
            return fusion_vector, None

        h_graph = self.graph_project(graph_vector)
        h_gru = self.gru_project(sequence_vector)
        h_deep = self.deep_project(deep_vector)
        gate_input = torch.cat([h_graph, h_gru, h_deep], dim=-1)
        gate_logits = self.gate_layer(gate_input)
        gate_weights = torch.softmax(gate_logits, dim=-1)
        fused = (
            gate_weights[:, 0:1] * h_graph
            + gate_weights[:, 1:2] * h_gru
            + gate_weights[:, 2:3] * h_deep
        )
        return fused, gate_weights

    def forward(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
        item_sequence: torch.Tensor | None = None,
        return_gate_weights: bool = False,
        return_attention_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        graph_output = self._compute_graph_embeddings(return_attention_weights=return_attention_weights)
        if self.graph_encoder_type == "gat" and return_attention_weights:
            node_embeddings, attention_weights = graph_output
        else:
            node_embeddings = graph_output
            attention_weights = None

        user_node_idx = user_idx
        item_node_idx = item_idx + self.num_users

        user_graph = node_embeddings[user_node_idx]
        item_graph = node_embeddings[item_node_idx]
        graph_vector = torch.cat([user_graph, item_graph], dim=-1)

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

        deep_vector = self.deep_crossing(graph_vector)
        fused, gate_weights = self._fuse_vectors(graph_vector, sequence_vector, deep_vector)

        raw_output = self.scoring_layer(fused).squeeze(-1)
        sigmoid_output = torch.sigmoid(raw_output)
        output = 1.0 + 4.0 * sigmoid_output

        if return_gate_weights or return_attention_weights:
            extra: dict[str, torch.Tensor | None] = {
                "gate_weights": gate_weights if return_gate_weights else None,
                "attention_weights": attention_weights if return_attention_weights else None,
            }
            return output, extra
        return output

    def predict(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
        item_sequence: torch.Tensor | None = None,
        return_gate_weights: bool = False,
        return_attention_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self.eval()
        with torch.no_grad():
            return self.forward(
                user_idx,
                item_idx,
                item_sequence,
                return_gate_weights=return_gate_weights,
                return_attention_weights=return_attention_weights,
            )
