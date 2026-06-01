from __future__ import annotations

import numpy as np
import torch


def _to_numpy(array: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def mse(preds: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray) -> float:
    preds = _to_numpy(preds)
    targets = _to_numpy(targets)
    return float(np.mean((preds - targets) ** 2))


def rmse(preds: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray) -> float:
    return float(np.sqrt(mse(preds, targets)))


def mae(preds: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray) -> float:
    preds = _to_numpy(preds)
    targets = _to_numpy(targets)
    return float(np.mean(np.abs(preds - targets)))


def rating_accuracy(preds: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray) -> float:
    preds = _to_numpy(preds)
    targets = _to_numpy(targets)
    preds = np.clip(preds, 1.0, 5.0)
    rounded_preds = np.rint(preds).astype(int)
    rounded_targets = np.rint(targets).astype(int)
    return float(np.mean(rounded_preds == rounded_targets))
