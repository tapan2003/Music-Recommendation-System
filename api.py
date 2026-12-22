import json
from pathlib import Path

import numpy as np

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


class Favorites(BaseModel):
    track_ids: list[str] = Field(min_length=1, max_length=20)
    limit: int = Field(default=10, ge=1, le=50)


@app.get("/health")
def health():
    return {"status": "ready", "tracks": len(model.tracks), "artist_model": catalog["model"] if catalog is not None else None}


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


@app.get("/listeners/{user_id}/recommendations")
def recommend_artists(user_id: int, limit: int = Query(default=10, ge=1, le=50)):
    if catalog is None:
        raise HTTPException(status_code=503, detail="Train the artist model first")
    index = user_indices.get(user_id)
    if index is None or "users" not in embeddings:
        scores = embeddings["popularity"].copy()
    else:
        scores = embeddings["users"][index] @ embeddings["items"].T
    known = catalog["known"][index] if index is not None else []
    scores[known] = -np.inf
    top = np.argsort(-scores, kind="stable")[:limit]
    return {
        "model": catalog["model"] if index is not None else "popularity",
        "known_artists": [catalog["artists"][i] for i in known],
        "recommendations": [catalog["artists"][i] for i in top if np.isfinite(scores[i])],
    }
