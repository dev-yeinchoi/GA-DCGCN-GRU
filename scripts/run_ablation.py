from __future__ import annotations

from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_ORDER = ["dcgcngru", "dcgcngru_gate", "dagcngru", "ga_dcgcngru"]


def main() -> None:
    python_executable = sys.executable
    script_path = PROJECT_ROOT / "scripts" / "train_graph_model.py"

    for model_name in MODEL_ORDER:
        print(f"--- ablation: {model_name} 학습/평가 시작 ---")
        subprocess.run(
            [python_executable, str(script_path), "--model", model_name],
            check=True,
        )
        print(f"--- ablation: {model_name} 완료 ---\n")

    print("Ablation study 실행이 모두 완료되었습니다.")


if __name__ == "__main__":
    main()
