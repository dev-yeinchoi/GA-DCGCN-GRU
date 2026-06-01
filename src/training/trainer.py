from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from tqdm import tqdm

import config
from logging_utils import get_logger
from src.utils.checkpoint import save_checkpoint

logger = get_logger(__name__)


class Trainer:
    """PyTorch 모델 학습 루프와 early stopping을 처리합니다."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        device: torch.device | str = config.DEVICE,
        patience: int = config.EARLY_STOPPING_PATIENCE,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = torch.device(device)
        self.patience = patience
        self.best_rmse = math.inf
        self.best_epoch = 0
        self.history: dict[str, list[float]] = {"train_loss": [], "valid_loss": []}

    def fit(self, train_loader, valid_loader, max_epochs: int, checkpoint_path: Path) -> dict[str, list[float]]:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, max_epochs + 1):
            train_loss = self._train_epoch(train_loader)
            valid_loss = self._evaluate(valid_loader)

            self.history["train_loss"].append(train_loss)
            self.history["valid_loss"].append(valid_loss)

            valid_rmse = self._compute_rmse(valid_loader)
            logger.info(
                "Epoch %d / %d: train_loss=%.6f, valid_loss=%.6f, valid_rmse=%.6f",
                epoch,
                max_epochs,
                train_loss,
                valid_loss,
                valid_rmse,
            )
            if valid_rmse < self.best_rmse:
                self.best_rmse = valid_rmse
                self.best_epoch = epoch
                save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    path=checkpoint_path,
                    extra={"valid_rmse": valid_rmse},
                )
                logger.info("새로운 베스트 모델 저장: %s (valid_rmse=%.6f)", checkpoint_path, valid_rmse)

            if epoch - self.best_epoch >= self.patience:
                logger.info("Early stopping: no improvement for %d epochs", self.patience)
                break

        return self.history

    def _train_epoch(self, train_loader) -> float:
        self.model.train()
        total_loss = 0.0
        count = 0

        for batch in tqdm(train_loader, desc="학습", leave=False):
            user_idx = batch["user_idx"].to(self.device)
            item_idx = batch["item_idx"].to(self.device)
            ratings = batch["rating"].to(self.device)
            item_sequence = batch.get("item_sequence", None)
            if item_sequence is not None:
                item_sequence = item_sequence.to(self.device)

            self.optimizer.zero_grad()
            if item_sequence is not None:
                outputs = self.model(user_idx, item_idx, item_sequence)
            else:
                outputs = self.model(user_idx, item_idx)
            loss = self.criterion(outputs, ratings)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * ratings.size(0)
            count += ratings.size(0)

        return total_loss / max(count, 1)

    def _evaluate(self, data_loader) -> float:
        self.model.eval()
        total_loss = 0.0
        count = 0

        with torch.no_grad():
            for batch in tqdm(data_loader, desc="검증", leave=False):
                user_idx = batch["user_idx"].to(self.device)
                item_idx = batch["item_idx"].to(self.device)
                ratings = batch["rating"].to(self.device)
                item_sequence = batch.get("item_sequence", None)
                if item_sequence is not None:
                    item_sequence = item_sequence.to(self.device)
                if item_sequence is not None:
                    outputs = self.model(user_idx, item_idx, item_sequence)
                else:
                    outputs = self.model(user_idx, item_idx)
                loss = self.criterion(outputs, ratings)
                total_loss += loss.item() * ratings.size(0)
                count += ratings.size(0)

        return total_loss / max(count, 1)

    def _compute_rmse(self, data_loader) -> float:
        self.model.eval()
        total_loss = 0.0
        count = 0

        with torch.no_grad():
            for batch in tqdm(data_loader, desc="RMSE 계산", leave=False):
                user_idx = batch["user_idx"].to(self.device)
                item_idx = batch["item_idx"].to(self.device)
                ratings = batch["rating"].to(self.device)
                item_sequence = batch.get("item_sequence", None)
                if item_sequence is not None:
                    item_sequence = item_sequence.to(self.device)
                if item_sequence is not None:
                    outputs = self.model(user_idx, item_idx, item_sequence)
                else:
                    outputs = self.model(user_idx, item_idx)
                total_loss += torch.sum((outputs - ratings) ** 2).item()
                count += ratings.size(0)

        return float((total_loss / max(count, 1)) ** 0.5)
