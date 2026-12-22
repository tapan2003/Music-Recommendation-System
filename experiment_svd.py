import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import diags
from sklearn.utils.extmath import randomized_svd

from data import load_data, ranking_metrics, split_data
from experiment_knn import interaction_matrix


def evaluate_factors(user_vectors, item_vectors, train, targets, previous=None):
    ranks = []
    for start in range(0, len(train), 128):
        end = min(start + 128, len(train))
        scores = user_vectors[start:end] @ item_vectors.T
        for offset, user in enumerate(range(start, end)):
            target = targets[user]
            if target < 0:
                continue
            seen = set(train[user])
            if previous is not None and previous[user] >= 0:
                seen.add(int(previous[user]))
            row = scores[offset]
            row[list(seen)] = -np.inf
            score = row[target]
            ranks.append(1 + np.count_nonzero(row > score) + np.count_nonzero(row[:target] == score))
    return ranking_metrics(ranks, len(train))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/lastfm/hetrec2011-lastfm-2k.zip"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/svd"))
    args = parser.parse_args()
    histories, _, counts = load_data(args.data)
    users, catalog, train, validation, test = split_data(histories, 42)
    binary, weighted = interaction_matrix(users, catalog, train, counts)
    popularity = np.asarray(binary.sum(axis=0)).ravel()
    trials, best = [], None
    for mode, matrix in [("binary", binary), ("log_play_count", weighted)]:
        for power in (0.0, 0.25, 0.5):
            scaled = matrix @ diags(popularity ** (-power))
            u, singular_values, vh = randomized_svd(scaled, n_components=128, n_iter=5, random_state=42)
            for dimension in (32, 64, 128):
                user_vectors = u[:, :dimension] * singular_values[:dimension]
                item_vectors = vh[:dimension].T
                metrics = evaluate_factors(user_vectors, item_vectors, train, validation)
                trial = {"interaction_features": mode, "popularity_penalty": power, "dimension": dimension, "validation": metrics}
                trials.append(trial)
                print(mode, power, dimension, round(metrics["ndcg@20"], 4), flush=True)
                if best is None or metrics["ndcg@20"] > best[0]["validation"]["ndcg@20"]:
                    best = (trial, user_vectors.copy(), item_vectors.copy())
    trial, user_vectors, item_vectors = best
    result = {"seed": 42, "trials": trials, "selected": trial, "test": evaluate_factors(user_vectors, item_vectors, train, test, previous=validation)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(args.output / "model.npz", users=user_vectors, items=item_vectors, user_ids=users, artist_ids=catalog)
    print(json.dumps({"selected": trial, "test": result["test"]}, indent=2))


if __name__ == "__main__":
    main()
