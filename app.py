from pathlib import Path

import streamlit as st

from src.spotify_clustering.pipeline import load_dataset, train_cluster_model
from src.spotify_clustering.recommender import recommend_similar_songs


DATA_PATH = Path("data/raw/dataset.csv")


def main() -> None:
    st.set_page_config(page_title="Spotify Song Clustering", page_icon="🎵", layout="wide")
    st.title("Spotify Song Clustering Explorer")
    st.caption("Choose a song and get similar recommendations.")

    if not DATA_PATH.exists():
        st.error(
            "Dataset not found. Put `dataset.csv` inside `data/raw/` and rerun the app."
        )
        st.stop()

    df = load_dataset(DATA_PATH)
    model = train_cluster_model(df)
    clustered_df = model.data.copy()

    st.sidebar.header("Controls")
    song_names = (
        clustered_df["track_name"].fillna("Unknown Song")
        + " - "
        + clustered_df["artists"].fillna("Unknown Artist")
    ).tolist()
    selected_label = st.sidebar.selectbox("Choose a song", song_names)
    selected_index = song_names.index(selected_label)
    top_n = st.sidebar.slider("Recommendations", min_value=3, max_value=10, value=5)

    st.subheader("Recommendations")
    selected_row = clustered_df.iloc[selected_index]
    st.write(
        f"Selected: **{selected_row['track_name']}** by **{selected_row['artists']}**"
    )
    recommendations = recommend_similar_songs(clustered_df, selected_index, top_n=top_n)
    st.dataframe(
        recommendations[["track_name", "artists", "track_genre", "similarity_score"]],
        width="stretch",
    )


if __name__ == "__main__":
    main()
