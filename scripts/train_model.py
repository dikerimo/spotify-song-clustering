

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.spotify_clustering.pipeline import load_dataset, save_model, train_cluster_model


DATA_PATH = Path("data/raw/dataset.csv")
MODEL_PATH = Path("models/kmeans_pipeline.joblib")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Put `dataset.csv` inside `data/raw/`."
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_PATH)
    artifacts = train_cluster_model(df)
    save_model(artifacts, MODEL_PATH)

    print(f"Saved model to {MODEL_PATH}")
    print(f"Selected model: {artifacts.model_name}")
    print("Comparison results:")
    print(artifacts.comparison_results.to_string(index=False))
    print(f"Clustered {len(artifacts.data):,} songs")


if __name__ == "__main__":
    main()
