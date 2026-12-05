# Simulateur de flux de transactions : rejeu de transactions reelles + metadonnees Faker
import argparse
import json
import random
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from faker import Faker


class TransactionSimulator:
    def __init__(self, source, feature_cols, label_col="Class", seed=42, locale="fr_FR"):
        missing = [c for c in list(feature_cols) + [label_col] if c not in source.columns]
        if missing:
            raise ValueError("Colonnes absentes de la source : " + str(missing))
        self.feature_cols = list(feature_cols)
        self.source_index = source.index.to_numpy()
        self.X = source[self.feature_cols].to_numpy(dtype=float)
        self.y = source[label_col].to_numpy(dtype=int)
        self.rng = np.random.default_rng(seed)
        self.id_rng = random.Random(seed)
        self.fake = Faker(locale)
        self.fake.seed_instance(seed)
        self.counter = 0

    def _cycle(self, idx):
        # parcourt idx dans un ordre aleatoire, puis recommence quand tout a ete utilise
        while True:
            for i in self.rng.permutation(idx):
                yield int(i)

    def _row_indices(self, fraud_rate):
        all_idx = np.arange(len(self.y))
        if fraud_rate is None:
            yield from self._cycle(all_idx)
            return
        frauds = self._cycle(np.where(self.y == 1)[0])
        normals = self._cycle(np.where(self.y == 0)[0])
        while True:
            yield next(frauds) if self.rng.random() < fraud_rate else next(normals)

    def _metadata(self):
        return {
            "card_holder": self.fake.name(),
            "card_last4": "%04d" % int(self.rng.integers(0, 10000)),
            "merchant": self.fake.company(),
            "city": self.fake.city(),
            "country": self.fake.country_code(),
        }

    def _event(self, i):
        self.counter += 1
        return {
            "transaction_id": str(uuid.UUID(int=self.id_rng.getrandbits(128), version=4)),
            "sequence": self.counter,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "features": dict(zip(self.feature_cols, [float(v) for v in self.X[i]])),
            "metadata": self._metadata(),
            "true_label": int(self.y[i]),
            "source_index": int(self.source_index[i]),
        }

    def stream(self, n=None, tps=None, fraud_rate=None):
        if fraud_rate is not None and not (0.0 < fraud_rate < 1.0):
            raise ValueError("fraud_rate doit etre dans ]0, 1[ ou None")
        if fraud_rate is not None and (self.y.sum() == 0 or (self.y == 0).sum() == 0):
            raise ValueError("la source doit contenir les deux classes")
        start = time.perf_counter()
        for k, i in enumerate(self._row_indices(fraud_rate)):
            if n is not None and k >= n:
                return
            if tps:
                wait = start + k / tps - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            yield self._event(i)


def to_api_payload(event):
    # message envoye a l'API : ni vraie etiquette, ni metadonnees
    return {"transaction_id": event["transaction_id"], "features": event["features"]}


def write_jsonl(events, path):
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for e in events:
            print(json.dumps(e, ensure_ascii=False), file=f)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="Genere un flux de transactions simulees (rejeu du jeu de test)")
    parser.add_argument("--csv", default="data/creditcard.csv")
    parser.add_argument("--meta", default="models/model_meta.json")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--tps", type=float, default=None)
    parser.add_argument("--fraud-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/stream.jsonl")
    args = parser.parse_args()

    from src.data import load_dedup, split_train_test
    with open(args.meta, encoding="utf-8") as f:
        feats = json.load(f)["features"]
    df = load_dedup(args.csv)
    _, X_test, _, y_test = split_train_test(df)
    source = X_test.copy()
    source["Class"] = y_test
    sim = TransactionSimulator(source, feats, seed=args.seed)
    n = write_jsonl(sim.stream(n=args.n, tps=args.tps, fraud_rate=args.fraud_rate), args.out)
    print(n, "evenements ecrits dans", args.out)


if __name__ == "__main__":
    main()
