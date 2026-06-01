from __future__ import annotations

from pathlib import Path

import pandas as pd

import config


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")
    return pd.read_csv(path)


def deduplicate_latest(df: pd.DataFrame, keys: list[str], timestamp_col: str = "created_at") -> pd.DataFrame:
    if timestamp_col not in df.columns:
        return df.drop_duplicates(subset=keys, keep="last")

    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    df = df.sort_values(by=keys + [timestamp_col], ascending=[True] * len(keys) + [True])
    return df.drop_duplicates(subset=keys, keep="last")


def clean_graph_results(input_path: Path, output_path: Path) -> pd.DataFrame:
    df = load_csv(input_path)
    df = deduplicate_latest(df, ["model_name", "eval_scope"], timestamp_col="created_at")

    model_order = ["dcgcngru", "dcgcngru_gate", "dagcngru", "ga_dcgcngru"]
    eval_scope_order = ["full", "warm_start"]

    df["model_order"] = df["model_name"].apply(lambda name: model_order.index(name) if name in model_order else len(model_order))
    df["eval_scope_order"] = df["eval_scope"].map({"full": 0, "warm_start": 1}).fillna(2)

    df = df.sort_values(by=["model_order", "eval_scope_order"]).reset_index(drop=True)
    df = df.drop(columns=["model_order", "eval_scope_order"], errors="ignore")

    expected_columns = [
        "model_name",
        "eval_scope",
        "dataset",
        "category",
        "train_size",
        "valid_size",
        "test_size",
        "warm_start_size",
        "warm_start_ratio",
        "graph_encoder_type",
        "fusion_type",
        "gat_heads",
        "gat_dropout",
        "checkpoint_path",
        "seed",
        "created_at",
        "mse",
        "rmse",
        "mae",
        "accuracy",
        "fallback_count",
        "fallback_ratio",
    ]
    existing = [col for col in expected_columns if col in df.columns]
    remaining = [col for col in df.columns if col not in existing]
    df = df[existing + remaining]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def clean_gate_weights(input_path: Path, output_path: Path) -> pd.DataFrame:
    df = load_csv(input_path)
    if "eval_scope" in df.columns:
        df["eval_scope"] = df["eval_scope"].replace({"warm": "warm_start"})

    df = deduplicate_latest(df, ["model_name", "eval_scope"], timestamp_col="created_at")

    rename_map = {
        "gate_weight_mean_0": "graph_gate_mean",
        "gate_weight_mean_1": "gru_gate_mean",
        "gate_weight_mean_2": "deep_crossing_gate_mean",
        "gate_weight_std_0": "graph_gate_std",
        "gate_weight_std_1": "gru_gate_std",
        "gate_weight_std_2": "deep_crossing_gate_std",
    }
    df = df.rename(columns=rename_map)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def clean_baseline_results(input_path: Path, output_path: Path) -> pd.DataFrame:
    df = load_csv(input_path)
    df = deduplicate_latest(df, ["model_name", "eval_scope"], timestamp_col="created_at")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def build_final_comparison_table(
    baseline_df: pd.DataFrame,
    graph_df: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    baseline_df = baseline_df.copy()
    graph_df = graph_df.copy()

    baseline_df["graph_encoder_type"] = baseline_df.get("graph_encoder_type", "")
    baseline_df["fusion_type"] = baseline_df.get("fusion_type", "")

    common_cols = [
        "model_name",
        "eval_scope",
        "graph_encoder_type",
        "fusion_type",
        "rmse",
        "mae",
        "accuracy",
        "fallback_ratio",
        "warm_start_size",
        "warm_start_ratio",
    ]

    baseline_df = baseline_df[[col for col in common_cols if col in baseline_df.columns]].copy()
    graph_df = graph_df[[col for col in common_cols if col in graph_df.columns]].copy()

    combined = pd.concat([baseline_df, graph_df], ignore_index=True, sort=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    return combined


def main() -> None:
    graph_in = Path(config.RESULTS_DIR) / "graph_model_results.csv"
    graph_out = Path(config.RESULTS_DIR) / "graph_model_results_clean.csv"
    gate_in = Path(config.RESULTS_DIR) / "gate_weights_summary.csv"
    gate_out = Path(config.RESULTS_DIR) / "gate_weights_summary_clean.csv"
    baseline_in = Path(config.RESULTS_DIR) / "baseline_results.csv"
    baseline_out = Path(config.RESULTS_DIR) / "baseline_results_clean.csv"
    final_out = Path(config.RESULTS_DIR) / "final_comparison_table.csv"

    clean_graph = clean_graph_results(graph_in, graph_out)
    clean_gate = clean_gate_weights(gate_in, gate_out)
    clean_baseline = clean_baseline_results(baseline_in, baseline_out)
    build_final_comparison_table(clean_baseline, clean_graph, final_out)

    print(f"Saved cleaned graph results: {graph_out}")
    print(f"Saved cleaned gate summary: {gate_out}")
    print(f"Saved cleaned baseline results: {baseline_out}")
    print(f"Saved final comparison table: {final_out}")


if __name__ == "__main__":
    main()
