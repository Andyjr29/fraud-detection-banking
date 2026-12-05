# API de detection de fraude : sert le modele XGBoost de l'etape 4
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
_log_lock = threading.Lock()


class Transaction(BaseModel):
    transaction_id: str = Field(..., min_length=1)
    features: dict[str, float]


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    threshold: float
    latency_ms: float


def _log_prediction(path, pred):
    line = {"timestamp": datetime.now(timezone.utc).isoformat(), **pred.model_dump()}
    with _log_lock:
        with open(path, "a", encoding="utf-8") as f:
            print(json.dumps(line), file=f)


@asynccontextmanager
async def lifespan(app):
    model_dir = Path(os.environ.get("MODEL_DIR", ROOT / "models"))
    meta = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
    model = XGBClassifier()
    model.load_model(str(model_dir / meta["model_file"]))
    app.state.model = model
    app.state.features = list(meta["features"])
    app.state.threshold = float(meta["threshold"])
    log_path = Path(os.environ.get("PREDICTION_LOG", ROOT / "logs" / "predictions.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    app.state.log_path = log_path
    # echauffement : la premiere prediction est plus lente
    model.predict_proba(np.zeros((1, len(app.state.features))))
    yield


app = FastAPI(title="Fraud detection API", version="1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    st = request.app.state
    return {"status": "ok", "model_loaded": True, "n_features": len(st.features), "threshold": st.threshold}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction, background: BackgroundTasks, request: Request):
    t0 = time.perf_counter()
    st = request.app.state
    missing = [c for c in st.features if c not in tx.features]
    unexpected = [c for c in tx.features if c not in st.features]
    if missing or unexpected:
        raise HTTPException(status_code=422, detail={"missing_features": missing, "unexpected_features": unexpected})
    x = np.array([[tx.features[c] for c in st.features]], dtype=np.float64)
    if not np.isfinite(x).all():
        raise HTTPException(status_code=422, detail="les features doivent etre des nombres finis")
    proba = float(st.model.predict_proba(x)[0, 1])
    pred = Prediction(
        transaction_id=tx.transaction_id,
        fraud_probability=proba,
        is_fraud=bool(proba >= st.threshold),
        threshold=st.threshold,
        latency_ms=(time.perf_counter() - t0) * 1000,
    )
    background.add_task(_log_prediction, st.log_path, pred)
    return pred
