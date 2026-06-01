from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")
    return pd.read_csv(path)


def prepare_plot_style() -> None:
    sns.set_theme(style="whitegrid")
    font_family = "Apple SD Gothic Neo"
    plt.rcParams.update({
        "font.family": font_family,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 300,
    })


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rmse_by_scope(df: pd.DataFrame, scope: str, output_path: Path) -> None:
    filtered = df[df["eval_scope"] == scope].copy()
    if filtered.empty:
        raise ValueError(f"해당 eval_scope 데이터가 없습니다: {scope}")

    order = [
        "global_mean",
        "user_item_mean",
        "mf",
        "deep_crossing",
        "dcgcngru",
        "dcgcngru_gate",
        "dagcngru",
        "ga_dcgcngru",
    ]
    filtered = filtered[filtered["model_name"].isin(order)].copy()
    filtered["model_name"] = pd.Categorical(filtered["model_name"], categories=order, ordered=True)
    filtered = filtered.sort_values("model_name")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(
        x="model_name",
        y="rmse",
        data=filtered,
        color=sns.color_palette("muted", n_colors=1)[0],
        ax=ax,
        order=order,
    )
    ax.set_title("{} RMSE 비교".format("전체 평가" if scope == "full" else "Warm-start 평가"))
    ax.set_xlabel("모델")
    ax.set_ylabel("RMSE")
    ax.set_ylim(0, filtered["rmse"].max() * 1.1)
    for p in ax.patches:
        ax.annotate(
            f"{p.get_height():.3f}",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    save_figure(fig, output_path)


def plot_graph_ablation_rmse(df: pd.DataFrame, output_path: Path) -> None:
    filtered = df[df["model_name"].isin(["dcgcngru", "dcgcngru_gate", "dagcngru", "ga_dcgcngru"])]
    if filtered.empty:
        raise ValueError("graph ablation 모델 데이터가 없습니다.")

    fig, ax = plt.subplots(figsize=(9, 5))
    palette = sns.color_palette("pastel", n_colors=filtered["eval_scope"].nunique())
    sns.barplot(
        x="model_name",
        y="rmse",
        hue="eval_scope",
        data=filtered,
        palette=palette,
        ax=ax,
    )
    ax.set_title("그래프 ablation RMSE 비교")
    ax.set_xlabel("모델")
    ax.set_ylabel("RMSE")
    ax.legend(title="평가 범위", loc="upper right")
    save_figure(fig, output_path)


def plot_gate_weights(df: pd.DataFrame, output_path: Path) -> None:
    filtered = df[df["model_name"].isin(["dcgcngru_gate", "ga_dcgcngru"])]
    if filtered.empty:
        raise ValueError("gate weights 비교 데이터가 없습니다.")

    melt_cols = [
        "graph_gate_mean",
        "gru_gate_mean",
        "deep_crossing_gate_mean",
    ]
    long_df = filtered.melt(
        id_vars=["model_name", "eval_scope"],
        value_vars=melt_cols,
        var_name="gate_type",
        value_name="gate_mean",
    )
    long_df["gate_type"] = long_df["gate_type"].replace(
        {
            "graph_gate_mean": "graph gate",
            "gru_gate_mean": "gru gate",
            "deep_crossing_gate_mean": "deep crossing gate",
        }
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    palette = sns.color_palette("colorblind", n_colors=long_df["gate_type"].nunique())
    sns.barplot(
        x="model_name",
        y="gate_mean",
        hue="gate_type",
        data=long_df,
        palette=palette,
        ax=ax,
    )
    ax.set_title("게이트 평균 비교: GCN/GAT + Gated Fusion")
    ax.set_xlabel("모델")
    ax.set_ylabel("게이트 평균")
    ax.legend(title="게이트 타입", loc="upper right")
    save_figure(fig, output_path)


def plot_fallback_ratio(df: pd.DataFrame, output_path: Path) -> None:
    filtered = df[df["eval_scope"] == "full"].copy()
    if filtered.empty:
        raise ValueError("full scope fallback ratio 데이터가 없습니다.")

    order = ["dcgcngru", "dcgcngru_gate", "dagcngru", "ga_dcgcngru"]
    filtered = filtered[filtered["model_name"].isin(order)]
    filtered["model_name"] = pd.Categorical(filtered["model_name"], categories=order, ordered=True)
    filtered = filtered.sort_values("model_name")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(
        x="model_name",
        y="fallback_ratio",
        data=filtered,
        color=sns.color_palette("muted", n_colors=1)[0],
        ax=ax,
        order=order,
    )
    ax.set_title("전체 테스트 fallback 비율 비교")
    ax.set_xlabel("모델")
    ax.set_ylabel("fallback ratio")
    ax.set_ylim(0, filtered["fallback_ratio"].max() * 1.1)
    for p in ax.patches:
        ax.annotate(
            f"{p.get_height():.3f}",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    save_figure(fig, output_path)


def main() -> None:
    prepare_plot_style()

    final_path = Path(config.RESULTS_DIR) / "final_comparison_table.csv"
    graph_clean_path = Path(config.RESULTS_DIR) / "graph_model_results_clean.csv"
    gate_clean_path = Path(config.RESULTS_DIR) / "gate_weights_summary_clean.csv"

    final_df = load_csv(final_path)
    graph_df = load_csv(graph_clean_path)
    gate_df = load_csv(gate_clean_path)

    figures_dir = Path(config.FIGURES_DIR)
    plot_rmse_by_scope(final_df, "full", figures_dir / "full_rmse_comparison.png")
    plot_rmse_by_scope(final_df, "warm_start", figures_dir / "warm_start_rmse_comparison.png")
    plot_graph_ablation_rmse(final_df, figures_dir / "graph_ablation_rmse.png")
    plot_gate_weights(gate_df, figures_dir / "gate_weights_comparison.png")
    plot_fallback_ratio(final_df, figures_dir / "fallback_ratio_comparison.png")

    print(f"Saved figures to {figures_dir}")


if __name__ == "__main__":
    main()
