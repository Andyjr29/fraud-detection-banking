import time

import numpy as np
import pandas as pd
import pytest

from src.simulator import TransactionSimulator, to_api_payload

FEATS = ["Time", "V1", "Amount"]


def make_source(n=400, n_fraud=20):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"Time": np.arange(n, dtype=float), "V1": rng.normal(size=n), "Amount": rng.exponential(50, n)})
    df["Class"] = 0
    df.loc[df.index[:n_fraud], "Class"] = 1
    return df


def test_n_events_and_keys():
    sim = TransactionSimulator(make_source(), FEATS, seed=1)
    events = list(sim.stream(n=25))
    assert len(events) == 25
    assert set(events[0]) == {"transaction_id", "sequence", "timestamp", "features", "metadata", "true_label", "source_index"}
    assert list(events[0]["features"]) == FEATS
    assert [e["sequence"] for e in events] == list(range(1, 26))


def test_api_payload_hides_label_and_metadata():
    sim = TransactionSimulator(make_source(), FEATS, seed=1)
    payload = to_api_payload(next(sim.stream(n=1)))
    assert set(payload) == {"transaction_id", "features"}
    assert "true_label" not in str(payload) and "merchant" not in str(payload)


def test_reproducible_with_same_seed():
    a = [(e["transaction_id"], e["features"], e["metadata"], e["true_label"]) for e in TransactionSimulator(make_source(), FEATS, seed=7).stream(n=30)]
    b = [(e["transaction_id"], e["features"], e["metadata"], e["true_label"]) for e in TransactionSimulator(make_source(), FEATS, seed=7).stream(n=30)]
    assert a == b


def test_transaction_ids_unique():
    ids = [e["transaction_id"] for e in TransactionSimulator(make_source(), FEATS, seed=3).stream(n=300)]
    assert len(set(ids)) == 300


def test_natural_rate_replays_each_row_once_per_cycle():
    src = make_source()
    events = list(TransactionSimulator(src, FEATS, seed=2).stream(n=len(src)))
    assert sorted(e["source_index"] for e in events) == sorted(src.index.tolist())


def test_fraud_rate_is_close_to_target():
    sim = TransactionSimulator(make_source(), FEATS, seed=4)
    labels = [e["true_label"] for e in sim.stream(n=2000, fraud_rate=0.30)]
    assert abs(np.mean(labels) - 0.30) < 0.05


def test_pacing_respects_tps():
    sim = TransactionSimulator(make_source(), FEATS, seed=5)
    t0 = time.perf_counter()
    list(sim.stream(n=11, tps=50))
    assert time.perf_counter() - t0 >= 0.18


def test_errors():
    with pytest.raises(ValueError):
        TransactionSimulator(make_source().drop(columns="V1"), FEATS)
    sim = TransactionSimulator(make_source(), FEATS)
    with pytest.raises(ValueError):
        list(sim.stream(n=3, fraud_rate=1.5))
