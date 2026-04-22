from __future__ import annotations

import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances

from src.spotify_clustering.pipeline import FEATURE_COLUMNS


def build_cluster_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("cluster")
        .agg(
            songs=("track_name", "count"),
            avg_popularity=("popularity", "mean"),
            top_genre=("track_genre", lambda s: s.mode().iat[0] if not s.mode().empty else "n/a"),
            avg_energy=("energy", "mean"),
            avg_valence=("valence", "mean"),
        )
        .reset_index()
    )
    return summary.sort_values("songs", ascending=False)


def recommend_similar_songs(
    df: pd.DataFrame,
    selected_index: int,
    top_n: int = 5,
) -> pd.DataFrame:
    if selected_index not in df.index:
        raise IndexError("Selected song index is not in the dataset.")

    selected_cluster = df.loc[selected_index, "cluster"]
    cluster_df = df[df["cluster"] == selected_cluster].copy()

    feature_matrix = cluster_df[FEATURE_COLUMNS]
    selected_vector = df.loc[[selected_index], FEATURE_COLUMNS]
    distances = euclidean_distances(feature_matrix, selected_vector).ravel()

    cluster_df["similarity_score"] = 1 / (1 + distances)
    cluster_df = cluster_df.drop(index=selected_index, errors="ignore")

    return cluster_df.sort_values("similarity_score", ascending=False).head(top_n)
