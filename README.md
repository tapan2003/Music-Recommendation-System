# Music Recommendation System

An end-to-end music discovery application with two modes: similar songs based on audio and artist metadata, and personalized artist recommendations based on implicit listening feedback.

## Datasets

- [Top 10,000 Spotify songs](https://www.kaggle.com/datasets/joebeachcapital/top-10000-spotify-songs-1960-now/data): 9,999 raw records, 9,950 unique tracks after dropping invalid identifiers and duplicate URIs.
- [HetRec 2011 Last.fm 2K](https://grouplens.org/datasets/hetrec-2011/): 92,834 listening records from 1,892 anonymized users and 17,632 artists. The benchmark is for non-commercial use. Download the original archive from GroupLens and save it as `data/lastfm/hetrec2011-lastfm-2k.zip`; MD5 `296d61afe4e8632b173fc2dd3be20ce2`. The raw archive and generated embeddings are kept local.

## Run

```bash
pip install -r requirements.txt
python train.py --epochs 12
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the application or `/docs` for the API. The track recommender works before artist-model training; the artist tab needs the generated artifacts. Training uses CPU PyTorch and two threads. Results below come from seed 42 and 12 epochs.

## How it works

### Content-based song retrieval

The original exploratory notebook uses TF-IDF, MinMax scaling, PCA and cosine similarity. The application keeps separate sparse TF-IDF features for artist names and genres alongside scaled audio features. Normalize each feature group and the concatenation. A user's selected favorite tracks are averaged into one normalized profile; rank catalog tracks by dot product with that profile (cosine similarity). Exclude selected tracks and duplicate title/artist variants. The feature index is computed once, avoiding a dense all-pairs similarity matrix at every request.

### Personalized artist recommendations

Use Last.fm listening records as implicit positive feedback. Compare three models:

1. Popularity: count training listeners per artist.
2. Matrix factorization: learn 64-dimensional user and item embeddings with Bayesian Personalized Ranking loss, `-log sigmoid(score_positive - score_negative)`; sample negatives outside each user's training interactions.
3. Two-tower model: add a small MLP after each user/item embedding, and use the same inner-product objective.

The dataset contains aggregate listening counts without interaction timestamps. Users with at least three distinct artists are eligible; randomly hold out two artists per user, one for validation and one for test. Construct the candidate catalog from training artists only. Select each checkpoint and the deployment model by validation NDCG@20. Test ranking excludes training and validation positives; unseen held-out artists are explicitly excluded and reported. All methods use the same candidate catalog and evaluated users; tie order is deterministic. No online engagement improvement is inferred.

## Results

Seed 42; 1,883 eligible users, 17,182 training-catalog artists, 89,058 training interactions. Test evaluation covers 1,669 users and excludes 214 held-out artists absent from training. One relevant held-out artist per user, so Recall@K also equals hit rate.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---|---:|---:|---:|---:|
| Popularity | 8.63% | 4.53% | 12.52% | 5.51% |
| Matrix factorization | **17.91%** | **10.77%** | **24.75%** | **12.50%** |
| Two-tower | 10.19% | 5.65% | 14.80% | 6.81% |

Matrix factorization won validation NDCG@20 (12.33%) and is served. The extra neural layers did not improve this sparse dataset under the chosen training budget. Full per-epoch logs and evaluation results are in `results.json`. The song recommendation mode does not have listening-history ground truth and is not included in this comparison. The two datasets use different item granularity (tracks vs artists); results apply only to artist recommendation.

## API and interface

- `GET /tracks?q=...`: search songs or artists in the Spotify catalog.
- `POST /recommendations`: recommend songs based on one or more favorite track IDs.
- `GET /listeners`: list available anonymized benchmark listener IDs.
- `GET /listeners/{id}/recommendations`: rank artists for a known listener; use popularity for an unknown listener.
- `GET /health`: check readiness and model name.

The browser interface includes song search, favorite selection, recommendations, listener selection, and known artist history. Training artifacts are saved locally and loaded at API startup.

## Project files

- `content-based-music-recommendation-system.ipynb`: original exploratory notebook.
- `recommender.py`: sparse content feature index and search/recommendation logic.
- `train.py`: data split, models, training and ranking evaluation.
- `api.py`: FastAPI and model serving.
- `index.html`: browser frontend.
- `results.json`: measured experimental results.

## Limitations and future work

Random holdout is suitable for a first offline benchmark, but not a real-time temporal test. The current collaborative model uses known listener and artist IDs; new listeners receive popular recommendations. Future extensions could use session data, content features for unseen artists, and retrieval/reranking if justified by measured quality. The application is a local demonstration rather than a hosted service.
