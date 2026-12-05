# Calculs du dashboard : lecture des journaux, jointure avec les etiquettes, metriques
import json
from pathlib import Path

import numpy as np
import pandas as pd

PRED_COLS = ["timestamp", "transaction_id", "fraud_probability", "is_fraud", "threshold", "latency_ms"]
LABEL_COLS = ["transaction_id", "true_label"]
META_COLS = ["merchant", "city", "country", "card_last4"]

# fenetre d'analyse : libelle -> duree en secondes (None = tout l'historique)
WINDOWS = {
    "5 dernières minutes": 300,
    "15 dernières minutes": 900,
    "dernière heure": 3600,
    "tout l'historique": None,
}


def load_jsonl(path):
    # lit un fichier JSONL en ignorant les lignes vides ou incompletes (ecriture en cours)
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def load_predictions(path):
    df = pd.DataFrame(load_jsonl(path))
    if df.empty:
        return pd.DataFrame(columns=PRED_COLS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["is_fraud"] = df["is_fraud"].astype(bool)
    return df.sort_values("timestamp").reset_index(drop=True)


def load_labels(path):
    df = pd.DataFrame(load_jsonl(path))
    if df.empty or "true_label" not in df:
        return pd.DataFrame(columns=LABEL_COLS + META_COLS)
    out = df[LABEL_COLS].copy()
    if "metadata" in df:
        meta = pd.json_normalize(df["metadata"].apply(lambda m: m if isinstance(m, dict) else {}))
        for c in META_COLS:
            out[c] = meta[c].to_numpy() if c in meta else None
    return out.drop_duplicates("transaction_id").reset_index(drop=True)


def join_labels(pred, labels):
    # ne garde que les predictions dont l'etiquette est connue
    if pred.empty or labels.empty:
        return pred.iloc[0:0].assign(true_label=pd.Series(dtype=int))
    return pred.merge(labels, on="transaction_id", how="inner")


def apply_window(df, seconds, ref_time):
    if df.empty or seconds is None or ref_time is None:
        return df
    return df[df["timestamp"] >= ref_time - pd.Timedelta(seconds=seconds)]


def confusion_counts(joined):
    if joined.empty:
        return None
    y = joined["true_label"].to_numpy().astype(int)
    p = joined["is_fraud"].to_numpy().astype(int)
    return {
        "tp": int(((y == 1) & (p == 1)).sum()),
        "fp": int(((y == 0) & (p == 1)).sum()),
        "fn": int(((y == 1) & (p == 0)).sum()),
        "tn": int(((y == 0) & (p == 0)).sum()),
    }


def classification_metrics(c):
    # c : dict tp, fp, fn, tn ; renvoie None quand la metrique n'est pas definie
    if c is None:
        return {"precision": None, "recall": None, "f2": None}
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f2 = None
    if precision is not None and recall is not None and (4 * precision + recall) > 0:
        f2 = 5 * precision * recall / (4 * precision + recall)
    return {"precision": precision, "recall": recall, "f2": f2}


def latency_stats(series):
    s = pd.Series(series).dropna()
    if s.empty:
        return None
    return {"median": float(s.median()), "p95": float(s.quantile(0.95)),
            "p99": float(s.quantile(0.99)), "max": float(s.max())}


def bucket_seconds(span_seconds, max_buckets=60):
    for step in (1, 5, 10, 30, 60, 300, 900, 3600):
        if span_seconds / step <= max_buckets:
            return step
    return 3600


def time_series(pred):
    # transactions, alertes et latences par tranche de temps
    if pred.empty:
        return pd.DataFrame(columns=["timestamp", "n", "alerts", "lat_median", "lat_p95", "lat_p99"])
    span = (pred["timestamp"].max() - pred["timestamp"].min()).total_seconds()
    freq = "%ds" % bucket_seconds(span)
    g = pred.set_index("timestamp").groupby(pd.Grouper(freq=freq))
    out = g.agg(
        n=("transaction_id", "size"),
        alerts=("is_fraud", "sum"),
        lat_median=("latency_ms", "median"),
        lat_p95=("latency_ms", lambda s: s.quantile(0.95)),
        lat_p99=("latency_ms", lambda s: s.quantile(0.99)),
    )
    return out.reset_index()


def pr_by_threshold(joined, max_points=3000):
    # precision et rappel pour chaque seuil possible (parcours des scores par ordre decroissant)
    cols = ["threshold", "precision", "recall"]
    if joined.empty or int(joined["true_label"].sum()) == 0:
        return pd.DataFrame(columns=cols)
    p = joined["fraud_probability"].to_numpy(dtype=float)
    y = joined["true_label"].to_numpy().astype(int)
    order = np.argsort(-p, kind="stable")
    p, y = p[order], y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    last_of_value = np.r_[p[1:] != p[:-1], True]   # un seul point par valeur de score
    tp, fp, thr = tp[last_of_value], fp[last_of_value], p[last_of_value]
    out = pd.DataFrame({"threshold": thr, "precision": tp / (tp + fp), "recall": tp / y.sum()})
    if len(out) > max_points:
        out = out.iloc[np.unique(np.linspace(0, len(out) - 1, max_points).astype(int))]
    return out.reset_index(drop=True)


def point_at_threshold(joined, threshold):
    # precision et rappel pour un seuil donne
    c = confusion_counts(joined.assign(is_fraud=joined["fraud_probability"] >= threshold)) if not joined.empty else None
    return classification_metrics(c)
