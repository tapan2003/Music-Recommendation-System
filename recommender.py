from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, normalize


AUDIO_FEATURES = [
    "Danceability", "Energy", "Acousticness", "Instrumentalness",
    "Liveness", "Valence", "Tempo", "Time Signature", "Loudness",
]


class MusicRecommender:
    def __init__(self, dataset: Path):
        columns = ["Track URI", "Track Name", "Artist Name(s)", "Artist Genres", *AUDIO_FEATURES]
        tracks = pd.read_csv(dataset, usecols=columns)
        tracks = tracks.dropna(subset=["Track URI", "Track Name", "Artist Name(s)"])
        tracks = tracks.drop_duplicates(subset="Track URI").reset_index(drop=True)
        tracks["Artist Genres"] = tracks["Artist Genres"].fillna("")
        for column in AUDIO_FEATURES:
            tracks[column] = pd.to_numeric(tracks[column], errors="coerce")
            tracks[column] = tracks[column].fillna(tracks[column].median()).fillna(0)

        genres = TfidfVectorizer().fit_transform(tracks["Artist Genres"])
        artists = TfidfVectorizer().fit_transform(tracks["Artist Name(s)"])
        audio = csr_matrix(MinMaxScaler().fit_transform(tracks[AUDIO_FEATURES]))
        self.features = normalize(hstack([normalize(genres), normalize(artists), normalize(audio)]).tocsr())
        self.tracks = tracks
        self.ids = {uri: i for i, uri in enumerate(tracks["Track URI"])}

    def _track(self, index: int) -> dict:
        row = self.tracks.iloc[index]
        return {"id": row["Track URI"], "title": row["Track Name"], "artist": row["Artist Name(s)"]}

    def search(self, query: str, limit: int = 15) -> list[dict]:
        matches = self.tracks["Track Name"].str.contains(query, case=False, regex=False)
        matches |= self.tracks["Artist Name(s)"].str.contains(query, case=False, regex=False)
        return [self._track(int(i)) for i in np.flatnonzero(matches.to_numpy())[:limit]]

    def recommend(self, track_ids: list[str], limit: int = 10) -> list[dict]:
        if not track_ids:
            raise ValueError("Select at least one favorite track")
        indices = sorted({self.ids[track_id] for track_id in track_ids})
        profile = normalize(csr_matrix(self.features[indices].mean(axis=0)))
        scores = (self.features @ profile.T).toarray().ravel()
        scores[indices] = -np.inf
        results = []
        seen = {(self.tracks.iloc[i]["Track Name"].casefold(), self.tracks.iloc[i]["Artist Name(s)"].casefold()) for i in indices}
        for index in np.argsort(-scores, kind="stable"):
            if not np.isfinite(scores[index]):
                continue
            track = self._track(int(index))
            key = (track["title"].casefold(), track["artist"].casefold())
            if key in seen:
                continue
            seen.add(key)
            track["similarity"] = round(float(scores[index]), 5)
            results.append(track)
            if len(results) == limit:
                break
        return results
