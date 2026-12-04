"""Fonctions d'évaluation pour la détection de fraude."""
import time
import numpy as np
from sklearn.metrics import (precision_score, recall_score, fbeta_score,
                             average_precision_score, roc_auc_score,
                             precision_recall_curve, confusion_matrix)


def evaluate(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f2": fbeta_score(y_true, pred, beta=2, zero_division=0),
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def pick_threshold(y_true, proba, min_precision=0.90):
    """Seuil maximisant le rappel sous la contrainte precision >= min_precision.
    Retourne None si aucun seuil n'atteint la précision visée."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    prec, rec = prec[:-1], rec[:-1]
    ok = prec >= min_precision
    if not ok.any():
        return None
    idx = np.where(ok)[0][np.argmax(rec[ok])]
    return float(thr[idx])


def measure_latency(model, X, n=300):
    """Latence d'une prédiction unitaire (ms) : médiane, p95, max."""
    n = min(n, len(X))
    times = []
    for i in range(n):
        row = X.iloc[[i]]
        t0 = time.perf_counter()
        model.predict_proba(row)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "max_ms": float(t.max())}
