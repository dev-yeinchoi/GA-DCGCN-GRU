from __future__ import annotations

import sys
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가하여 상위 디렉토리 모듈을 import할 수 있게 함
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import config
from build_graph import build_train_graph
from load_amazon import load_amazon_reviews
from logging_utils import get_logger
from preprocess import encode_ids, filter_5core, preprocess_reviews
from seed import set_seed
from split import temporal_split

logger = get_logger(__name__)


def save_split(name: str, df: pd.DataFrame, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("%s 데이터 저장: %s", name, path)


def summarize(df: pd.DataFrame) -> dict[str, int | float]:
    num_users = df["user_idx"].nunique()
    num_items = df["item_idx"].nunique()
    interactions = len(df)
    sparsity = 1.0 - interactions / float(num_users * num_items)
    return {
        "num_users": num_users,
        "num_items": num_items,
        "interactions": interactions,
        "sparsity": sparsity,
    }


def describe_ratings(df: pd.DataFrame) -> str:
    description = df["rating"].describe().to_string()
    return description


def main() -> None:
    set_seed(config.RANDOM_SEED)
    logger.info("데이터 준비 파이프라인을 시작합니다.")

    raw_df = load_amazon_reviews()
    cleaned_df = preprocess_reviews(raw_df)
    filtered_df = filter_5core(cleaned_df)
    encoded_df = encode_ids(filtered_df)

    train_df, valid_df, test_df = temporal_split(encoded_df)
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    save_split("train", train_df, config.TRAIN_FILE)
    save_split("valid", valid_df, config.VALID_FILE)
    save_split("test", test_df, config.TEST_FILE)

    graph_data = build_train_graph(train_df)

    logger.info("데이터 준비 요약:")
    summary = summarize(encoded_df)
    logger.info(
        "users=%d, items=%d, interactions=%d, sparsity=%.6f",
        summary["num_users"],
        summary["num_items"],
        summary["interactions"],
        summary["sparsity"],
    )
    logger.info("rating 분포:\n%s", describe_ratings(encoded_df))
    logger.info("train=%d, valid=%d, test=%d", len(train_df), len(valid_df), len(test_df))
    num_users_all = graph_data.get("num_users_all", graph_data.get("num_users_train", 0))
    num_items_all = graph_data.get("num_items_all", graph_data.get("num_items_train", 0))
    logger.info("그래프 정보: num_users=%d, num_items=%d", num_users_all, num_items_all)


if __name__ == "__main__":
    main()
