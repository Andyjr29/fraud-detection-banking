# Rejoue un flux simule vers l'API et ecrit le journal du flux (avec la vraie etiquette)
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_dedup, split_train_test  # noqa: E402
from src.simulator import TransactionSimulator, to_api_payload  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Envoie un flux simule a l'API et journalise les etiquettes")
    ap.add_argument("--csv", default="data/creditcard.csv")
    ap.add_argument("--meta", default="models/model_meta.json")
    ap.add_argument("--api-url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--tps", type=float, default=50.0)
    ap.add_argument("--fraud-rate", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--log-dir", default="logs")
    a = ap.parse_args()

    feats = json.loads(Path(a.meta).read_text(encoding="utf-8"))["features"]
    df = load_dedup(a.csv)
    _, X_test, _, y_test = split_train_test(df)
    source = X_test.copy()
    source["Class"] = y_test
    sim = TransactionSimulator(source, feats, seed=a.seed)

    log_dir = Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "stream_meta.json").write_text(
        json.dumps({"fraud_rate": a.fraud_rate, "tps": a.tps, "n": a.n, "seed": a.seed}), encoding="utf-8")

    local = threading.local()
    errors = []

    def send(payload):
        if not hasattr(local, "s"):
            local.s = requests.Session()
        try:
            r = local.s.post(a.api_url + "/predict", json=payload, timeout=30)
            if r.status_code != 200:
                errors.append(r.status_code)
        except requests.exceptions.RequestException:
            errors.append("connexion")

    t0 = time.perf_counter()
    with open(log_dir / "stream.jsonl", "w", encoding="utf-8") as labels, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for e in sim.stream(n=a.n, tps=a.tps, fraud_rate=a.fraud_rate):
            line = {k: e[k] for k in ("transaction_id", "sequence", "timestamp", "true_label", "source_index", "metadata")}
            print(json.dumps(line, ensure_ascii=False), file=labels, flush=True)
            ex.submit(send, to_api_payload(e))
    elapsed = time.perf_counter() - t0
    print("%d evenements envoyes en %.1f s (%.1f tps), erreurs : %d" % (a.n, elapsed, a.n / elapsed, len(errors)))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
