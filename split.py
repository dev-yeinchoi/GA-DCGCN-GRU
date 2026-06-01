from __future__ import annotations

import pandas as pd

import config
from logging_utils import get_logger

logger = get_logger(__name__)


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """시간 순서를 유지한 채 train/valid/test를 분할합니다."""
    if df.empty:
        raise ValueError("분할할 데이터가 없습니다.")

    n_total = len(df)
    train_end = int(n_total * config.TRAIN_RATIO)
    valid_end = train_end + int(n_total * config.VALID_RATIO)

    train_df = df.iloc[:train_end].reset_index(drop=True)
    valid_df = df.iloc[train_end:valid_end].reset_index(drop=True)
    test_df = df.iloc[valid_end:].reset_index(drop=True)

    logger.info(
        "분할 완료: train=%d, valid=%d, test=%d",
        len(train_df),
        len(valid_df),
        len(test_df),
    )
    return train_df, valid_df, test_df
