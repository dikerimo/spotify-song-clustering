from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

DISPLAY_COLUMNS = [
    "track_name",
    "artists",
    "track_genre",
    "popularity",
]


@dataclass
class ClusterArtifacts:
    data: pd.DataFrame
    pipeline: Pipeline
    figure: object
    model_name: str
    comparison_results: pd.DataFrame


def load_dataset(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = set(FEATURE_COLUMNS + DISPLAY_COLUMNS)
    missing = sorted(required.difference(df.columns))
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Dataset is missing required columns: {missing_text}")

    df = df.drop_duplicates(subset=["track_name", "artists"]).copy()
    df = df[df[FEATURE_COLUMNS].notna().sum(axis=1) >= len(FEATURE_COLUMNS) - 2].copy()
    df.reset_index(drop=True, inplace=True)
    return df


def build_preprocessing_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def build_final_clusterer(n_clusters: int = 6) -> KMeans:
    return KMeans(n_clusters=n_clusters, n_init=20, random_state=42)


def build_comparison_clusterers(n_clusters: int = 6) -> dict[str, object]:
    return {
        "KMeans": KMeans(n_clusters=n_clusters, n_init=20, random_state=42),
        "Agglomerative": AgglomerativeClustering(n_clusters=n_clusters, linkage="ward"),
        "Spectral": SpectralClustering(
            n_clusters=n_clusters,
            affinity="nearest_neighbors",
            n_neighbors=15,
            assign_labels="kmeans",
            random_state=42,
        ),
        "DBSCAN": DBSCAN(eps=1.8, min_samples=10),
    }


def prepare_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, Pipeline]:
    feature_frame = df[FEATURE_COLUMNS].copy()
    preprocessing = build_preprocessing_pipeline()
    processed = preprocessing.fit_transform(feature_frame)
    return feature_frame, processed, preprocessing


def compare_clustering_models(
    processed: np.ndarray,
    n_clusters: int = 6,
    sample_size: int = 3000,
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    if len(processed) > sample_size:
        sample_indices = rng.choice(len(processed), size=sample_size, replace=False)
        eval_matrix = processed[sample_indices]
    else:
        eval_matrix = processed

    results: list[dict[str, float | str]] = []
    for model_name, clusterer in build_comparison_clusterers(n_clusters=n_clusters).items():
        labels = clusterer.fit_predict(eval_matrix)
        unique_labels = np.unique(labels)
        non_noise_labels = unique_labels[unique_labels != -1]
        if len(non_noise_labels) < 2:
            continue

        if -1 in unique_labels:
            mask = labels != -1
            metric_matrix = eval_matrix[mask]
            metric_labels = labels[mask]
        else:
            metric_matrix = eval_matrix
            metric_labels = labels

        results.append(
            {
                "model": model_name,
                "silhouette_score": silhouette_score(metric_matrix, metric_labels),
                "davies_bouldin_score": davies_bouldin_score(metric_matrix, metric_labels),
                "clusters_found": int(len(non_noise_labels)),
            }
        )

    comparison = pd.DataFrame(results)
    if comparison.empty:
        raise ValueError("Model comparison produced no valid clustering results.")

    comparison = comparison.sort_values(
        ["silhouette_score", "davies_bouldin_score"],
        ascending=[False, True],
    ).reset_index(drop=True)
    return comparison


def train_cluster_model(df: pd.DataFrame, n_clusters: int = 6) -> ClusterArtifacts:
    _, processed, preprocessing = prepare_feature_matrix(df)
    comparison = compare_clustering_models(processed, n_clusters=n_clusters)
    best_model_name = "KMeans"
    best_clusterer = build_final_clusterer(n_clusters=n_clusters)
    labels = best_clusterer.fit_predict(processed)

    pipeline = Pipeline(
        steps=[
            ("imputer", preprocessing.named_steps["imputer"]),
            ("scaler", preprocessing.named_steps["scaler"]),
            ("clusterer", best_clusterer),
        ]
    )

    projection = PCA(n_components=2, random_state=42).fit_transform(processed)

    clustered_df = df.copy()
    clustered_df["cluster"] = labels
    clustered_df["pca_1"] = projection[:, 0]
    clustered_df["pca_2"] = projection[:, 1]

    figure = px.scatter(
        clustered_df,
        x="pca_1",
        y="pca_2",
        color=clustered_df["cluster"].astype(str),
        hover_data=["track_name", "artists", "track_genre"],
        title="Spotify Song Clusters",
    )
    figure.update_traces(marker={"size": 7, "opacity": 0.75})

    return ClusterArtifacts(
        data=clustered_df,
        pipeline=pipeline,
        figure=figure,
        model_name=best_model_name,
        comparison_results=comparison,
    )


def save_model(artifacts: ClusterArtifacts, path: str | Path) -> None:
    payload = {
        "pipeline": artifacts.pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "model_name": artifacts.model_name,
        "comparison_results": artifacts.comparison_results,
    }
    joblib.dump(payload, path)
