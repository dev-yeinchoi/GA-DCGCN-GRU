from __future__ import annotations

import pandas as pd
from typing import Dict, Tuple

import config
from logging_utils import get_logger

logger = get_logger(__name__)


def preprocess_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """누락값 제거, 타입 변환, 시간 순 정렬을 수행합니다."""
    required_columns = ["user_id", "parent_asin", "rating", "timestamp"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"전처리할 필수 컬럼 누락: {missing_columns}")

    before_rows = len(df)
    df = df.dropna(subset=required_columns).copy()
    df["rating"] = df["rating"].astype(float)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()
    df = df.sort_values("timestamp").reset_index(drop=True)
    after_rows = len(df)

    logger.info(
        "전처리 완료: rows %d -> %d (user_id=%d, parent_asin=%d)",
        before_rows,
        after_rows,
        df["user_id"].nunique(),
        df["parent_asin"].nunique(),
    )
    return df


def filter_5core(df: pd.DataFrame) -> pd.DataFrame:
    """5-core 필터링을 반복하여 모든 사용자와 아이템이 최소 인터랙션을 만족하도록 합니다."""
    logger.info("5-core 필터링 시작: threshold=%d", config.MIN_INTERACTION_THRESHOLD)
    df_current = df.copy()
    previous_shape = (-1, -1)
    iteration = 0

    while True:
        iteration += 1
        user_counts = df_current["user_id"].value_counts()
        item_counts = df_current["parent_asin"].value_counts()
        valid_users = user_counts[user_counts >= config.MIN_INTERACTION_THRESHOLD].index
        valid_items = item_counts[item_counts >= config.MIN_INTERACTION_THRESHOLD].index

        filtered = df_current[df_current["user_id"].isin(valid_users) & df_current["parent_asin"].isin(valid_items)].copy()
        logger.info(
            " %d차 반복: rows %d -> %d, users %d, items %d",
            iteration,
            len(df_current),
            len(filtered),
            filtered["user_id"].nunique(),
            filtered["parent_asin"].nunique(),
        )

        if filtered.shape == df_current.shape or filtered.shape == previous_shape:
            break
        previous_shape = df_current.shape
        df_current = filtered

    logger.info(
        "5-core 필터링 완료: 최종 users=%d, items=%d, interactions=%d",
        df_current["user_id"].nunique(),
        df_current["parent_asin"].nunique(),
        len(df_current),
    )
    return df_current


def encode_ids(df: pd.DataFrame) -> pd.DataFrame:
    """사용자와 아이템을 정수 ID로 인코딩하고 매핑 파일을 저장합니다."""
    df = df.copy()
    df["user_idx"] = pd.Categorical(df["user_id"]).codes
    df["item_idx"] = pd.Categorical(df["parent_asin"]).codes

    df_user = pd.DataFrame({"user_id": df["user_id"].astype(str), "user_idx": df["user_idx"]}).drop_duplicates()
    df_item = pd.DataFrame({"parent_asin": df["parent_asin"].astype(str), "item_idx": df["item_idx"]}).drop_duplicates()

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df_user.to_csv(config.USER_MAPPING_FILE, index=False)
    df_item.to_csv(config.ITEM_MAPPING_FILE, index=False)

    logger.info(
        "ID 인코딩 완료: user_mapping=%s, item_mapping=%s",
        config.USER_MAPPING_FILE,
        config.ITEM_MAPPING_FILE,
    )
    return df
