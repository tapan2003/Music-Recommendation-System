import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from recommender import MusicRecommender


ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Music Recommendation API")
model = MusicRecommender(ROOT / "top_10000_1960-now.csv")
artifact_path = ROOT / "artifacts"
catalog = json.loads((artifact_path / "catalog.json").read_text(encoding="utf-8")) if (artifact_path / "catalog.json").exists() else None
embeddings = dict(np.load(artifact_path / "embeddings.npz")) if catalog is not None else None
user_indices = {user: i for i, user in enumerate(catalog["user_ids"])} if catalog is not None else {}
artist_indices = {artist["id"]: i for i, artist in enumerate(catalog["artists"])} if catalog is not None else {}
artist_model = catalog["model"] if catalog is not None else None
knn = None
knn_interactions = None
svd = None
svd_popularity_penalty = None
best_validation = -1.0
baseline_metrics = json.loads((artifact_path / "metrics.json").read_text(encoding="utf-8")) if catalog is not None else None
if baseline_metrics is not None:
    best_validation = baseline_metrics["models"][artist_model]["validation"]["ndcg@20"]
if catalog is not None and (artifact_path / "knn" / "model.npz").exists():
    candidate = dict(np.load(artifact_path / "knn" / "model.npz"))
    candidate_metrics = json.loads((artifact_path / "knn" / "metrics.json").read_text(encoding="utf-8"))
    same_catalog = np.array_equal(candidate["user_ids"], catalog["user_ids"]) and np.array_equal(candidate["artist_ids"], [artist["id"] for artist in catalog["artists"]])
    if same_catalog and candidate_metrics["seed"] == baseline_metrics["seed"] and candidate_metrics["selected"]["validation"]["ndcg@20"] > best_validation:
        knn = candidate
        knn_interactions = csr_matrix((knn["data"], knn["indices"], knn["indptr"]), shape=tuple(knn["shape"]))
        artist_model = "weighted_user_knn"
        best_validation = candidate_metrics["selected"]["validation"]["ndcg@20"]
if catalog is not None and (artifact_path / "svd" / "model.npz").exists():
    candidate = dict(np.load(artifact_path / "svd" / "model.npz"))
    candidate_metrics = json.loads((artifact_path / "svd" / "metrics.json").read_text(encoding="utf-8"))
    same_catalog = np.array_equal(candidate["user_ids"], catalog["user_ids"]) and np.array_equal(candidate["artist_ids"], [artist["id"] for artist in catalog["artists"]])
    if same_catalog and candidate_metrics["seed"] == baseline_metrics["seed"] and candidate_metrics["selected"]["validation"]["ndcg@20"] > best_validation:
        svd = candidate
        svd_popularity_penalty = candidate_metrics["selected"]["popularity_penalty"]
        artist_model = "truncated_svd"


class Favorites(BaseModel):
    track_ids: list[str] = Field(min_length=1, max_length=20)
    limit: int = Field(default=10, ge=1, le=50)


class ArtistFavorites(BaseModel):
    artist_ids: list[int] = Field(min_length=1, max_length=20)
    limit: int = Field(default=10, ge=1, le=50)


@app.get("/health")
def health():
    return {"status": "ready", "tracks": len(model.tracks), "artist_model": artist_model, "new_listener_personalization": svd is not None}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/tracks")
def search_tracks(q: str = Query(min_length=1), limit: int = Query(default=15, ge=1, le=50)):
    return model.search(q, limit)


@app.post("/recommendations")
def recommendations(request: Favorites):
    try:
        return model.recommend(request.track_ids, request.limit)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"Unknown track: {error.args[0]}") from error


@app.get("/listeners")
def listeners():
    if catalog is None:
        raise HTTPException(status_code=503, detail="Train the artist model first")
    return catalog["user_ids"]


@app.get("/artists")
def search_artists(q: str = Query(min_length=1), limit: int = Query(default=15, ge=1, le=50)):
    if catalog is None:
        raise HTTPException(status_code=503, detail="Train the artist model first")
    query = q.strip().casefold()
    if not query:
        raise HTTPException(status_code=422, detail="Enter an artist name")
    matches = [i for i, artist in enumerate(catalog["artists"]) if query in artist["name"].casefold()]
    matches.sort(key=lambda i: (catalog["artists"][i]["name"].casefold() != query, -embeddings["popularity"][i], i))
    return [catalog["artists"][i] for i in matches[:limit]]


@app.post("/artists/recommendations")
def recommend_from_favorites(request: ArtistFavorites):
    if svd is None:
        raise HTTPException(status_code=503, detail="Run the SVD experiment to enable new-listener personalization")
    try:
        indices = sorted({artist_indices[artist_id] for artist_id in request.artist_ids})
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"Unknown artist: {error.args[0]}") from error
    weights = embeddings["popularity"][indices] ** (-svd_popularity_penalty)
    profile = weights @ svd["items"][indices]
    scores = profile @ svd["items"].T
    scores[indices] = -np.inf
    top = np.argsort(-scores, kind="stable")[:request.limit]
    return {
        "model": "svd_favorite_profile",
        "favorites": [catalog["artists"][i] for i in indices],
        "recommendations": [catalog["artists"][i] for i in top if np.isfinite(scores[i])],
    }


@app.get("/listeners/{user_id}/recommendations")
def recommend_artists(user_id: int, limit: int = Query(default=10, ge=1, le=50)):
    if catalog is None:
        raise HTTPException(status_code=503, detail="Train the artist model first")
    index = user_indices.get(user_id)
    if index is None:
        scores = embeddings["popularity"].copy()
    elif svd is not None:
        scores = svd["users"][index] @ svd["items"].T
    elif knn is not None:
        scores = np.asarray(knn_interactions[knn["neighbors"][index]].T @ knn["weights"][index]).ravel()
        scores *= knn["penalty"]
    elif "users" not in embeddings:
        scores = embeddings["popularity"].copy()
    else:
        scores = embeddings["users"][index] @ embeddings["items"].T
    known = catalog["known"][index] if index is not None else []
    scores[known] = -np.inf
    top = np.argsort(-scores, kind="stable")[:limit]
    return {
        "model": artist_model if index is not None else "popularity",
        "known_artists": [catalog["artists"][i] for i in known],
        "recommendations": [catalog["artists"][i] for i in top if np.isfinite(scores[i])],
    }
