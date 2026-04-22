# Spotify Song Clustering

This project groups Spotify songs by audio features and recommends similar tracks. It is designed for users who want a simple way to explore song similarity and cluster-based music discovery.

## Screenshot

![App Screenshot](assets/appspotify.png)

## Project Goal

Spotify provides numerical audio features such as `danceability`, `energy`, `acousticness`, and `valence`. This project uses those features to discover natural groups of songs.

`Can we group songs into meaningful clusters using only their audio features, and use those clusters to recommend similar tracks?`

## What This Project Does

- loads a Spotify tracks dataset from Kaggle
- preprocesses audio features
- compares `KMeans`, `Agglomerative`, `Spectral`, and `DBSCAN` on a sample
- projects clusters into 2D with `PCA`
- recommends similar songs from the same cluster
- shows the result in a simple `Streamlit` app

## Dataset used

[Kaggle: Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotifytracks-dataset)

## Model Selection

Several clustering methods were compared on a subsample of the dataset using silhouette score and Davies-Bouldin score.

DBSCAN achieved the strongest clustering metrics on the subsample, but it produced only 2 clusters. KMeans, Spectral Clustering, and Agglomerative Clustering each produced 6 clusters, with KMeans performing best among those three.

For the final application, KMeans was selected because it provided more useful segmentation for recommendations and scaled better to the full dataset.


## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/train_model.py
streamlit run app.py
```

## Results

The project groups songs into clusters based on Spotify audio features and uses those clusters to recommend similar tracks. A comparison of multiple clustering methods showed that DBSCAN achieved the strongest metrics on a subsample, while KMeans provided the best balance between cluster structure and scalability for the full dataset.

The final app allows a user to select a song from the dataset and view recommendations based on songs assigned to the same cluster. The user can also manually pick the number of the recommendations they wish to get.

## Limitations

- recommendations are limited to songs already present in the dataset
- clustering quality depends only on the available Spotify audio features
- the app does not process raw uploaded audio files (could be done with librosa similar to my hit detector spotify project)
- cluster labels are numeric and not yet translated into human-readable music categories
- model comparison is performed on a subsample rather than the full dataset for computational reasons

