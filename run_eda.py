from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config
from logging_utils import get_logger

logger = get_logger(__name__)


def load_split_data() -> dict[str, pd.DataFrame]:
    """처리된 train/valid/test 데이터를 로드합니다."""
    files = {
        "train": config.TRAIN_FILE,
        "valid": config.VALID_FILE,
        "test": config.TEST_FILE,
    }
    data = {}
    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"{name} 데이터 파일을 찾을 수 없습니다: {path}")
        data[name] = pd.read_csv(path)
    return data


def save_figure(fig: plt.Figure, filename: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = config.FIGURES_DIR / filename
    fig.savefig(output_path, bbox_inches="tight")
    logger.info("EDA figure 저장: %s", output_path)


def plot_rating_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["rating"], bins=9, kde=False, ax=ax)
    ax.set_title("평점 분포")
    ax.set_xlabel("rating")
    ax.set_ylabel("count")
    save_figure(fig, "rating_distribution.png")
    plt.close(fig)


def plot_interaction_distribution(df: pd.DataFrame, column: str, filename: str, title: str) -> None:
    counts = df[column].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(counts, bins=50, log_scale=(False, True), ax=ax)
    ax.set_title(title)
    ax.set_xlabel("interaction count")
    ax.set_ylabel("number of {}".format(column))
    save_figure(fig, filename)
    plt.close(fig)


def main() -> None:
    logger.info("EDA 실행을 시작합니다.")
    data = load_split_data()
    plot_rating_distribution(pd.concat(data.values(), ignore_index=True))
    plot_interaction_distribution(data["train"], "user_idx", "user_interactions.png", "사용자 상호작용 분포")
    plot_interaction_distribution(data["train"], "item_idx", "item_interactions.png", "아이템 상호작용 분포")
    logger.info("EDA 실행이 완료되었습니다.")


if __name__ == "__main__":
    main()
