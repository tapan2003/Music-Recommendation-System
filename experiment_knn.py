import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.preprocessing import normalize

from data import load_data, ranking_metrics, split_data


def interaction_matrix(users, catalog, train, play_counts):
    rows, columns, weights = [], [], []
    for u, items in enumerate(train):
        for i in sorted(items):
            rows.append(u)
            columns.append(i)
            weights.append(np.log1p(play_counts[users[u], catalog[i]]))
    shape = (len(users), len(catalog))
    binary = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)), shape=shape)
    weighted = csr_matrix((np.array(weights, dtype=np.float32), (rows, columns)), shape=shape)
    return binary, weighted


def neighbor_matrix(interactions, limit):
    normalized = normalize(interactions)
    similarity = (normalized @ normalized.T).toarray()
    np.fill_diagonal(similarity, -np.inf)
    neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :limit]
    weights = np.take_along_axis(similarity, neighbors, axis=1)
    return neighbors, weights


def score_matrix(binary, neighbors, weights, k, penalty):
    rows = np.repeat(np.arange(binary.shape[0]), k)
    votes = csr_matrix((weights[:, :k].ravel(), (rows, neighbors[:, :k].ravel())), shape=(binary.shape[0], binary.shape[0]))
    return (votes @ binary @ diags(penalty)).tocsr()


def evaluate_scores(scores, train, targets, previous=None):
    ranks = []
    for user, target in enumerate(targets):
        if target < 0:
            continue
        row = scores.getrow(user).toarray().ravel()
        seen = set(train[user])
        if previous is not None and previous[user] >= 0:
            seen.add(int(previous[user]))
        row[list(seen)] = -np.inf
        score = row[target]
        ranks.append(1 + np.count_nonzero(row > score) + np.count_nonzero(row[:target] == score))
    return ranking_metrics(ranks, len(train))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/lastfm/hetrec2011-lastfm-2k.zip"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/knn"))
    args = parser.parse_args()
    histories, _, counts = load_data(args.data)
    users, catalog, train, validation, test = split_data(histories, 42)
    binary, weighted = interaction_matrix(users, catalog, train, counts)
    popularity = np.asarray(binary.sum(axis=0)).ravel()
    trials, best = [], None
    for mode, features in [("binary", binary), ("log_play_count", weighted)]:
        neighbors, weights = neighbor_matrix(features, 100)
        for k in (20, 50, 100):
            for power in (0.0, 0.25, 0.5):
                penalty = popularity ** (-power)
                scores = score_matrix(binary, neighbors, weights, k, penalty)
                metrics = evaluate_scores(scores, train, validation)
                trial = {"similarity_features": mode, "neighbors": k, "popularity_penalty": power, "validation": metrics}
                trials.append(trial)
                print(mode, k, power, round(metrics["ndcg@20"], 4), flush=True)
                if best is None or metrics["ndcg@20"] > best[0]["validation"]["ndcg@20"]:
                    best = (trial, neighbors[:, :k].copy(), weights[:, :k].copy(), penalty.copy())
    trial, neighbors, weights, penalty = best
    scores = score_matrix(binary, neighbors, weights, trial["neighbors"], penalty)
    result = {"seed": 42, "trials": trials, "selected": trial, "test": evaluate_scores(scores, train, test, previous=validation)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(args.output / "model.npz", neighbors=neighbors, weights=weights, penalty=penalty,
                        data=binary.data, indices=binary.indices, indptr=binary.indptr, shape=binary.shape,
                        user_ids=users, artist_ids=catalog)
    print(json.dumps({"selected": trial, "test": result["test"]}, indent=2))


if __name__ == "__main__":
    main()
