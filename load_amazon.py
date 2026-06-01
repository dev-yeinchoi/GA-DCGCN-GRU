from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import pandas as pd
from datasets import load_dataset

import config
from logging_utils import get_logger

logger = get_logger(__name__)

ESSENTIAL_COLUMNS = [
    "user_id",
    "parent_asin",
    "rating",
    "timestamp",
    "title",
    "text",
    "verified_purchase",
    "helpful_vote",
]

COLUMN_RENAME_MAP = {
    "reviewerID": "user_id",
    "reviewer_id": "user_id",
    "asin": "parent_asin",
    "product_id": "parent_asin",
    "star_rating": "rating",
    "review_body": "text",
    "review_headline": "title",
    "product_title": "title",
    "verified_purchase": "verified_purchase",
    "helpful_votes": "helpful_vote",
    "unix_review_time": "timestamp",
    "review_date": "review_date",
}


def load_amazon_reviews() -> pd.DataFrame:
    """HuggingFace datasets에서 Amazon Reviews'23 All Beauty 데이터를 로드합니다."""
    raw_path = config.RAW_DATA_FILE
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    if raw_path.exists():
        logger.info("로컬 raw 파일을 불러옵니다: %s", raw_path)
        return pd.read_csv(raw_path)

    logger.info(
        "HuggingFace 데이터셋 로드 시작: %s / %s",
        config.HF_DATASET_NAME,
        config.HF_DATASET_CONFIG,
    )

    try:
        dataset = load_dataset(
            config.HF_DATASET_NAME,
            config.HF_DATASET_CONFIG,
            split="full",
            trust_remote_code=True,
        )
    except Exception as exc:
        logger.error("HuggingFace 데이터셋 로드 실패: %s", exc)
        raise

    df = dataset.to_pandas()
    df = _normalize_columns(df)
    df = _select_columns(df)
    df.to_csv(raw_path, index=False)
    logger.info("raw 데이터를 로컬에 저장했습니다: %s", raw_path)
    return df


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """데이터 프레임의 컬럼 이름을 필요한 이름으로 정규화합니다."""
    rename_map = {src: dst for src, dst in COLUMN_RENAME_MAP.items() if src in df.columns}
    df = df.rename(columns=rename_map)

    if "timestamp" not in df.columns and "review_date" in df.columns:
        df["timestamp"] = pd.to_datetime(df["review_date"], errors="coerce").astype(int) // 10**9
    if "timestamp" not in df.columns:
        raise ValueError("데이터에 timestamp 정보를 찾을 수 없습니다. Amazon Reviews'23 데이터셋을 확인하세요.")

    return df


def _select_columns(df: pd.DataFrame) -> pd.DataFrame:
    """필수 컬럼만 선택하고 누락된 컬럼이 있으면 오류를 발생시킵니다."""
    available = [col for col in ESSENTIAL_COLUMNS if col in df.columns]
    missing = [col for col in ESSENTIAL_COLUMNS if col not in df.columns]
    if missing:
        logger.error("필수 컬럼이 누락되었습니다: %s", missing)
        raise ValueError(f"필수 컬럼 누락: {missing}")

    return df[ESSENTIAL_COLUMNS].copy()
