# Music Recommendation System

A music discovery app that recommends songs and artists based on your music preferences.

![Music Discovery application](assets/music-discovery.png)

## Features

- Search for songs and select favorite tracks to get similar recommendations.
- Search for favorite artists and get personalized recommendations, even as a new listener.
- Explore recommendations for existing anonymized Last.fm listeners.
- Compare multiple collaborative filtering models.
- Use the browser interface or FastAPI endpoints.

## Datasets

- [Spotify Top 10,000 Songs](https://www.kaggle.com/datasets/joebeachcapital/top-10000-spotify-songs-1960-now/data): 9,999 raw records and 9,950 unique tracks after cleaning. Used for content-based song recommendations.
- [HetRec 2011 Last.fm 2K](https://grouplens.org/datasets/hetrec-2011/): 92,834 listening records from 1,892 users and 17,632 artists. Used for personalized artist recommendations. The dataset is available for non-commercial use.

## How to run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the [Last.fm 2K archive](https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip) and place it at `data/lastfm/hetrec2011-lastfm-2k.zip`. Its MD5 checksum is `296d61afe4e8632b173fc2dd3be20ce2`.

Train and evaluate the models:

```bash
python train.py --epochs 12
python experiment_knn.py
python experiment_svd.py
```

Start the application:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the app or `http://127.0.0.1:8000/docs` for the API. The content-based song recommender works without training the artist models. Trained model files are stored locally in `artifacts/`.

## How the models work

### Song recommendations

The original notebook uses artist names, genres and audio features to find similar songs. The updated app uses TF-IDF for text and scales audio features such as energy and danceability. It combines the selected songs into a preference vector and finds similar tracks using cosine similarity. The sparse feature index is built once, which avoids computing every possible pair of songs for each request.

### Artist recommendations

I compared five approaches on Last.fm listening data:

| Model | Idea |
|---|---|
| Popularity | Recommend artists with the most training listeners. |
| Matrix factorization | Learn user and artist vectors using BPR ranking loss. |
| Two-tower model | Use two small neural networks to learn user and artist vectors. |
| Weighted user KNN | Find similar listeners and recommend artists they listen to. |
| Truncated SVD | Learn a low-dimensional representation of the user-artist matrix. |

For KNN, I tested different neighbor counts and used log-transformed play counts and a popularity adjustment. For SVD, I tested different embedding sizes, input weighting and popularity adjustments. The best settings were chosen using the validation set.

### Recommendations for new listeners

A new listener selects favorite artists instead of choosing an existing listener ID. The app uses the trained SVD artist vectors to build a temporary preference vector. It compares that vector with all artist vectors and excludes the selected favorites. No retraining is needed. When no preferences or history are available, the benchmark listener endpoint can return popular artists.

## Results

I randomly held out two artists per eligible listener, one for validation and one for testing, using seed 42. The training split contains 89,058 interactions from 1,883 users and 17,182 artists. All models rank the same training-known catalog for each user. Test results cover 1,669 users, with 214 cold-start targets excluded because those artists are absent from training.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---|---:|---:|---:|---:|
| Popularity | 8.63% | 4.53% | 12.52% | 5.51% |
| Matrix factorization | 17.91% | 10.77% | 24.75% | 12.50% |
| Two-tower | 10.19% | 5.65% | 14.80% | 6.81% |
| Weighted user KNN | 22.17% | 13.00% | 29.96% | 14.97% |
| Truncated SVD | **25.22%** | **15.45%** | **33.73%** | **17.59%** |

Recall@20 tells us how often the held-out artist appears among the top 20 recommendations. NDCG@20 also rewards placing that artist higher in the list.

The best model was 128-dimensional SVD with binary feedback and inverse-popularity exponent 0.25. It achieved the highest validation NDCG@20 (17.57%) and is used by the application. The two-tower model performed worse than simpler methods in these experiments. The results of earlier tests were visible before subsequent experiments; all further settings were chosen on validation data.

## Project structure

- `content-based-music-recommendation-system.ipynb`: original exploratory notebook.
- `recommender.py`: song search and content-based recommendations.
- `data.py`: reading Last.fm data, splitting it and calculating metrics.
- `train.py`: popularity, matrix factorization and two-tower training.
- `experiment_knn.py` and `experiment_svd.py`: additional experiments.
- `api.py`: backend and recommendation endpoints.
- `index.html`: browser interface.
- `results.json`, `knn_results.json`, `svd_results.json`: measured results.

## API endpoints

| Endpoint | Purpose |
|---|---|
| `GET /tracks?q=...` | Search tracks. |
| `POST /recommendations` | Recommend songs from favorite track IDs. |
| `GET /artists?q=...` | Search artists. |
| `POST /artists/recommendations` | Recommend artists from favorite artist IDs. |
| `GET /listeners` | List anonymized listener IDs. |
| `GET /listeners/{id}/recommendations` | Recommend artists for a known listener. |
| `GET /health` | Check which models are ready. |

## Limitations

Last.fm listening counts do not have event timestamps, so the benchmark uses a random holdout. The test scores measure recommendations for existing listeners, rather than the new-listener interface. The Spotify data contains song information, while Last.fm has artist listening histories, so the two tasks are evaluated separately. The app is a local demo, and the raw Last.fm data and generated model files are kept outside Git.
