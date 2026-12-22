import csv
import io
import zipfile

import numpy as np


def load_data(archive):
    histories, play_counts = {}, {}
    with zipfile.ZipFile(archive) as data:
        interactions = list(csv.DictReader(io.StringIO(data.read("user_artists.dat").decode("utf-8")), delimiter="\t"))
        artists = list(csv.DictReader(io.StringIO(data.read("artists.dat").decode("utf-8", errors="replace")), delimiter="\t"))
    for row in interactions:
        user, artist = int(row["userID"]), int(row["artistID"])
        histories.setdefault(user, set()).add(artist)
        play_counts[user, artist] = int(row["weight"])
    names = {int(row["id"]): row["name"] for row in artists}
    return histories, names, play_counts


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


def ranking_metrics(ranks, users):
    ranks = np.asarray(ranks)
    if not len(ranks):
        raise ValueError("No held-out targets are in the training catalog")
    result = {"evaluated_users": len(ranks), "cold_targets_excluded": users - len(ranks)}
    for k in (10, 20):
        result[f"recall@{k}"] = float(np.mean(ranks <= k))
        result[f"ndcg@{k}"] = float(np.mean(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0)))
    result["mrr"] = float(np.mean(1 / ranks))
    return result
