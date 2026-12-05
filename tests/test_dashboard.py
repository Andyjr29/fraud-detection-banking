import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from dashboard import figures as F
from dashboard import metrics as M


def make_pred(n=200, n_fraud=10, seed=0, start="2026-12-05T10:00:00+00:00"):
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n, freq="1s", tz="UTC")
    y = np.zeros(n, dtype=int)
    y[:n_fraud] = 1
    rng.shuffle(y)
    proba = np.where(y == 1, rng.uniform(0.5, 1.0, n), rng.uniform(0.0, 0.5, n))
    pred = pd.DataFrame({
        "timestamp": ts, "transaction_id": ["t%d" % i for i in range(n)], "fraud_probability": proba,
        "is_fraud": proba >= 0.7, "threshold": 0.7, "latency_ms": rng.uniform(0.5, 3.0, n),
    })
    labels = pd.DataFrame({"transaction_id": pred["transaction_id"], "true_label": y})
    return pred, labels


def test_load_jsonl_ignores_truncated_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": ', encoding="utf-8")
    assert M.load_jsonl(p) == [{"a": 1}, {"a": 2}]
    assert M.load_jsonl(tmp_path / "absent.jsonl") == []


def test_classification_metrics_known_values():
    m = M.classification_metrics({"tp": 2, "fp": 1, "fn": 1, "tn": 6})
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3) and m["f2"] == pytest.approx(2 / 3)
    none = M.classification_metrics({"tp": 0, "fp": 0, "fn": 0, "tn": 5})
    assert none["precision"] is None and none["recall"] is None and none["f2"] is None
    assert M.classification_metrics(None)["f2"] is None


def test_confusion_counts_and_join():
    pred, labels = make_pred()
    joined = M.join_labels(pred, labels)
    c = M.confusion_counts(joined)
    assert c["tp"] + c["fp"] + c["fn"] + c["tn"] == len(pred)
    assert c["tp"] + c["fn"] == int(labels["true_label"].sum())
    assert M.join_labels(pred, labels.iloc[0:0]).empty
    assert M.confusion_counts(joined.iloc[0:0]) is None


def test_pr_by_threshold_separable_scores():
    joined = pd.DataFrame({"fraud_probability": [0.9, 0.8, 0.3, 0.2, 0.1], "true_label": [1, 1, 0, 0, 0]})
    curve = M.pr_by_threshold(joined)
    row = curve[curve["threshold"] == 0.8].iloc[0]
    assert row["precision"] == 1.0 and row["recall"] == 1.0
    assert curve["recall"].is_monotonic_increasing is False or curve["recall"].iloc[-1] == 1.0
    assert M.pr_by_threshold(joined.assign(true_label=0)).empty


def test_point_at_threshold_matches_decisions():
    pred, labels = make_pred()
    joined = M.join_labels(pred, labels)
    direct = M.classification_metrics(M.confusion_counts(joined))
    at = M.point_at_threshold(joined, 0.7)
    assert at["precision"] == pytest.approx(direct["precision"]) and at["recall"] == pytest.approx(direct["recall"])


def test_time_series_counts_and_buckets():
    pred, _ = make_pred(n=300)
    ts = M.time_series(pred)
    assert int(ts["n"].sum()) == 300 and int(ts["alerts"].sum()) == int(pred["is_fraud"].sum())
    assert len(ts) <= 61
    assert M.bucket_seconds(30) == 1 and M.bucket_seconds(3600) == 60 and M.bucket_seconds(10 ** 7) == 3600
    assert M.time_series(pred.iloc[0:0]).empty


def test_apply_window():
    pred, _ = make_pred(n=100)
    ref = pred["timestamp"].max()
    assert len(M.apply_window(pred, 10, ref)) == 11
    assert len(M.apply_window(pred, None, ref)) == 100


def test_latency_stats():
    s = M.latency_stats([1, 2, 3, 4, 100])
    assert s["median"] == 3 and s["max"] == 100
    assert M.latency_stats([]) is None


def test_figures_with_and_without_data():
    pred, labels = make_pred()
    joined = M.join_labels(pred, labels)
    ts = M.time_series(pred)
    curve = M.pr_by_threshold(joined)
    figs = [F.fig_volume(ts), F.fig_latency(ts), F.fig_proba(pred, joined, 0.7), F.fig_proba(pred, joined.iloc[0:0], 0.7),
            F.fig_confusion(M.confusion_counts(joined)), F.fig_pr(curve, M.point_at_threshold(joined, 0.7), 0.7)]
    assert all(isinstance(f, go.Figure) and len(f.data) >= 1 for f in figs)
    empties = [F.fig_volume(M.time_series(pred.iloc[0:0])), F.fig_latency(M.time_series(pred.iloc[0:0])),
               F.fig_proba(pred.iloc[0:0], joined.iloc[0:0], None), F.fig_confusion(None), F.fig_pr(M.pr_by_threshold(joined.iloc[0:0]), None, None)]
    assert all(len(f.layout.annotations) == 1 for f in empties)


def write_logs(tmp_path, pred, labels, with_meta=True, fraud_rate=None):
    with open(tmp_path / "predictions.jsonl", "w", encoding="utf-8") as f:
        for _, r in pred.iterrows():
            print(json.dumps({"timestamp": r["timestamp"].isoformat(), "transaction_id": r["transaction_id"],
                              "fraud_probability": float(r["fraud_probability"]), "is_fraud": bool(r["is_fraud"]),
                              "threshold": 0.7, "latency_ms": float(r["latency_ms"])}), file=f)
    if labels is not None:
        with open(tmp_path / "stream.jsonl", "w", encoding="utf-8") as f:
            for i, r in labels.iterrows():
                print(json.dumps({"transaction_id": r["transaction_id"], "true_label": int(r["true_label"]),
                                  "metadata": {"merchant": "M%d" % i, "city": "Ville", "country": "FR", "card_last4": "0000"}}), file=f)
    if with_meta:
        (tmp_path / "stream_meta.json").write_text(json.dumps({"fraud_rate": fraud_rate}), encoding="utf-8")


def test_build_view_with_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    pred, labels = make_pred()
    write_logs(tmp_path, pred, labels, fraud_rate=0.05)
    from dashboard import app as A
    out = A.build_view("tout l'historique")
    assert len(out) == 9
    banner, cards, *figs, table, status = out
    pred_w = pred
    rows = A.alerts_rows(pred_w, M.join_labels(pred_w, labels.assign(merchant="M", city="V")))
    assert len(cards) == 6 and len(rows) == min(10, int(pred["is_fraud"].sum())) and rows[0]["réalité"] in ("fraude", "normale")
    assert "Transactions scorées" in str(cards[0]) and "Th(" in str(table)
    assert "Mode démonstration" in str(banner)
    assert all(isinstance(f, go.Figure) for f in figs)


def test_build_view_without_labels_or_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    from dashboard import app as A
    out = A.build_view("tout l'historique")             # aucun journal
    assert len(out) == 9 and "Aucune prédiction" in str(out[0])
    pred, labels = make_pred()
    write_logs(tmp_path, pred, None, with_meta=False)   # predictions seules
    out = A.build_view("5 dernières minutes")
    assert "stream.jsonl" in str(out[0]) and out[6].layout.annotations


def test_summary_route(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    pred, labels = make_pred(n=50, n_fraud=5)
    write_logs(tmp_path, pred, labels)
    from dashboard import app as A
    body = A.server.test_client().get("/summary").get_json()
    assert body["n_predictions"] == 50 and body["n_labels"] == 50 and body["n_labeled"] == 50
