from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from recommender import MusicRecommender


app = FastAPI(title="Music Recommendation API")
model = MusicRecommender(Path(__file__).with_name("top_10000_1960-now.csv"))


class Favorites(BaseModel):
    track_ids: list[str] = Field(min_length=1, max_length=20)
    limit: int = Field(default=10, ge=1, le=50)


@app.get("/health")
def health():
    return {"status": "ready", "tracks": len(model.tracks)}


@app.get("/tracks")
def search_tracks(q: str = Query(min_length=1), limit: int = Query(default=15, ge=1, le=50)):
    return model.search(q, limit)


@app.post("/recommendations")
def recommendations(request: Favorites):
    try:
        return model.recommend(request.track_ids, request.limit)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"Unknown track: {error.args[0]}") from error
