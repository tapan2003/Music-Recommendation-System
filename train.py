import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load_data(archive):
    with zipfile.ZipFile(archive) as data:
        interactions = list(csv.DictReader(io.StringIO(data.read("user_artists.dat").decode("utf-8")), delimiter="\t"))
        artists = list(csv.DictReader(io.StringIO(data.read("artists.dat").decode("utf-8", errors="replace")), delimiter="\t"))
    histories = {}
    for row in interactions:
        histories.setdefault(int(row["userID"]), set()).add(int(row["artistID"]))
    names = {int(row["id"]): row["name"] for row in artists}
    return histories, names


def split_data(histories, seed):
    rng = np.random.default_rng(seed)
    users = sorted(user for user, items in histories.items() if len(items) >= 3)
    train, validation, test = [], [], []
    for user in users:
        items = rng.permutation(sorted(histories[user])).tolist()
        train.append(items[:-2])
        validation.append(items[-2])
        test.append(items[-1])
    catalog = sorted({item for items in train for item in items})
    lookup = {item: index for index, item in enumerate(catalog)}
    train = [set(lookup[item] for item in items) for items in train]
    validation = np.array([lookup.get(item, -1) for item in validation])
    test = np.array([lookup.get(item, -1) for item in test])
    return users, catalog, train, validation, test


class RetrievalModel(nn.Module):
    def __init__(self, n_users, n_items, neural=False, dimension=64):
        super().__init__()
        self.users = nn.Embedding(n_users, dimension)
        self.items = nn.Embedding(n_items, dimension)
        nn.init.normal_(self.users.weight, std=0.05)
        nn.init.normal_(self.items.weight, std=0.05)
        self.user_tower = nn.Sequential(nn.Linear(dimension, dimension), nn.ReLU(), nn.Linear(dimension, dimension)) if neural else nn.Identity()
        self.item_tower = nn.Sequential(nn.Linear(dimension, dimension), nn.ReLU(), nn.Linear(dimension, dimension)) if neural else nn.Identity()

    def forward(self, users, items):
        return (self.user_tower(self.users(users)) * self.item_tower(self.items(items))).sum(dim=-1)

    @torch.no_grad()
    def embeddings(self):
        return self.user_tower(self.users.weight).numpy(), self.item_tower(self.items.weight).numpy()


def evaluate(user_vectors, item_vectors, train, targets, previous=None, popularity=None):
    ranks = []
    for start in range(0, len(train), 128):
        end = min(start + 128, len(train))
        scores = np.tile(popularity, (end - start, 1)) if popularity is not None else user_vectors[start:end] @ item_vectors.T
        for offset, user in enumerate(range(start, end)):
            target = targets[user]
            if target < 0:
                continue
            seen = set(train[user])
            if previous is not None and previous[user] >= 0:
                seen.add(int(previous[user]))
            scores[offset, list(seen)] = -np.inf
            row = scores[offset]
            target_score = row[target]
            rank = 1 + np.count_nonzero(row > target_score) + np.count_nonzero(row[:target] == target_score)
            ranks.append(rank)
    ranks = np.array(ranks)
    result = {"evaluated_users": len(ranks), "cold_targets_excluded": len(train) - len(ranks)}
    for k in (10, 20):
        result[f"recall@{k}"] = float(np.mean(ranks <= k))
        result[f"ndcg@{k}"] = float(np.mean(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0)))
    result["mrr"] = float(np.mean(1 / ranks))
    return result


def train_model(train, validation, catalog_size, neural, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = RetrievalModel(len(train), catalog_size, neural)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-5)
    pairs = np.array([(u, item) for u, items in enumerate(train) for item in sorted(items)])
    best_score, best_state, history = -1, None, []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(pairs))
        total_loss = 0.0
        for start in range(0, len(order), 1024):
            batch = pairs[order[start:start + 1024]]
            users, positives = batch.T
            negatives = rng.integers(catalog_size, size=len(batch))
            for index, user in enumerate(users):
                while negatives[index] in train[user]:
                    negatives[index] = rng.integers(catalog_size)
            u, p, n = (torch.from_numpy(values.copy()) for values in (users, positives, negatives))
            loss = -F.logsigmoid(model(u, p) - model(u, n)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        metrics = evaluate(*model.embeddings(), train, validation)
        history.append({"epoch": epoch, "loss": total_loss / len(pairs), **metrics})
        if metrics["ndcg@20"] > best_score:
            best_score = metrics["ndcg@20"]
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        print(f"{'two-tower' if neural else 'matrix factorization'} epoch {epoch}: {history[-1]['loss']:.4f}, val NDCG@20 {metrics['ndcg@20']:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/lastfm/hetrec2011-lastfm-2k.zip"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    histories, names = load_data(args.data)
    users, catalog, train, validation, test = split_data(histories, args.seed)
    counts = np.bincount([i for items in train for i in items], minlength=len(catalog)).astype(float)
    results = {"seed": args.seed, "epochs": args.epochs, "split": "random per-user held-out validation/test; listening timestamps unavailable", "users": len(users), "artists": len(catalog), "training_interactions": sum(map(len, train)), "models": {}}
    results["models"]["popularity"] = {"validation": evaluate(None, None, train, validation, popularity=counts), "test": evaluate(None, None, train, test, previous=validation, popularity=counts)}
    best_name, best_vectors, best_validation = "popularity", None, results["models"]["popularity"]["validation"]["ndcg@20"]
    for neural, name in [(False, "matrix_factorization"), (True, "two_tower")]:
        model, history = train_model(train, validation, len(catalog), neural, args.seed, args.epochs)
        vectors = model.embeddings()
        val = evaluate(*vectors, train, validation)
        results["models"][name] = {"validation": val, "test": evaluate(*vectors, train, test, previous=validation), "history": history}
        if val["ndcg@20"] > best_validation:
            best_name, best_vectors, best_validation = name, vectors, val["ndcg@20"]
    results["selected_model"] = best_name
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.output / "catalog.json").write_text(json.dumps({"user_ids": users, "artists": [{"id": item, "name": names.get(item, str(item))} for item in catalog], "known": [sorted(items | ({int(validation[u])} if validation[u] >= 0 else set())) for u, items in enumerate(train)], "model": best_name}, ensure_ascii=False), encoding="utf-8")
    if best_vectors is None:
        np.savez_compressed(args.output / "embeddings.npz", popularity=counts)
    else:
        np.savez_compressed(args.output / "embeddings.npz", users=best_vectors[0], items=best_vectors[1], popularity=counts)
    print(json.dumps({name: {"validation": value["validation"], "test": value["test"]} for name, value in results["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
