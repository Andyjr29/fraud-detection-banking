import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
META = json.loads((ROOT / "models" / "model_meta.json").read_text(encoding="utf-8"))
FEATS = META["features"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    log = tmp_path / "pred.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    from api.main import app
    with TestClient(app) as c:
        yield c, log


def make_payload(seed=0, tid="t1"):
    rng = np.random.default_rng(seed)
    return {"transaction_id": tid, "features": {c: float(rng.normal()) for c in FEATS}}


def test_health(client):
    c, _ = client
    r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["n_features"] == len(FEATS)
    assert body["threshold"] == pytest.approx(META["threshold"])


def test_predict_structure_and_decision(client):
    c, _ = client
    r = c.post("/predict", json=make_payload())
    assert r.status_code == 200
    b = r.json()
    assert set(b) == {"transaction_id", "fraud_probability", "is_fraud", "threshold", "latency_ms"}
    assert 0.0 <= b["fraud_probability"] <= 1.0
    assert b["is_fraud"] == (b["fraud_probability"] >= b["threshold"])
    assert b["latency_ms"] >= 0


def test_parity_with_model_outside_api(client):
    c, _ = client
    model = XGBClassifier()
    model.load_model(str(ROOT / "models" / META["model_file"]))
    for seed in range(5):
        p = make_payload(seed, "t%d" % seed)
        api_p = c.post("/predict", json=p).json()["fraud_probability"]
        ref_p = float(model.predict_proba(pd.DataFrame([p["features"]])[FEATS])[0, 1])
        assert api_p == ref_p


def test_missing_feature_rejected(client):
    c, _ = client
    p = make_payload()
    p["features"].pop(FEATS[3])
    r = c.post("/predict", json=p)
    assert r.status_code == 422
    assert FEATS[3] in r.json()["detail"]["missing_features"]


def test_unexpected_feature_rejected(client):
    c, _ = client
    p = make_payload()
    p["features"]["colonne_inconnue"] = 1.0
    r = c.post("/predict", json=p)
    assert r.status_code == 422
    assert "colonne_inconnue" in r.json()["detail"]["unexpected_features"]


def test_non_numeric_rejected(client):
    c, _ = client
    p = make_payload()
    p["features"][FEATS[0]] = "abc"
    assert c.post("/predict", json=p).status_code == 422


def test_prediction_logged(client):
    c, log = client
    c.post("/predict", json=make_payload(tid="abc-123"))
    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1 and lines[0]["transaction_id"] == "abc-123"
    assert {"timestamp", "fraud_probability", "is_fraud", "latency_ms"} <= set(lines[0])
