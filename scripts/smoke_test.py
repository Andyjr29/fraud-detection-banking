# Test de fumee de l'API : sante, parite avec le modele, validation, latence
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent


def make_payload(feats, seed, tid):
    rng = np.random.default_rng(seed)
    return {"transaction_id": tid, "features": {c: float(rng.normal()) for c in feats}}


def wait_for_health(url, timeout=60):
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        try:
            r = requests.get(url + "/health", timeout=2)
            if r.status_code == 200:
                return r.json()
        except requests.exceptions.RequestException as e:
            last = e
        time.sleep(1)
    raise SystemExit("API injoignable apres %s s : %s" % (timeout, last))


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        raise SystemExit(1)


def stats(values):
    a = np.asarray(values, dtype=float)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-p95-ms", type=float, default=50.0)
    ap.add_argument("--out", default="latency.json")
    ap.add_argument("--count-file", default=None)
    a = ap.parse_args()

    meta = json.loads((ROOT / "models" / "model_meta.json").read_text(encoding="utf-8"))
    feats, thr = meta["features"], float(meta["threshold"])
    model = XGBClassifier()
    model.load_model(str(ROOT / "models" / meta["model_file"]))

    health = wait_for_health(a.url)
    check(health["status"] == "ok" and health["n_features"] == len(feats), "/health : service pret, %d features" % len(feats))
    check(abs(health["threshold"] - thr) < 1e-12, "seuil de l'API identique a models/model_meta.json")

    sess = requests.Session()
    valid_sent, max_diff, same_decision = 0, 0.0, True
    for i in range(20):
        pl = make_payload(feats, i, "parity-%d" % i)
        r = sess.post(a.url + "/predict", json=pl)
        valid_sent += 1
        if r.status_code != 200:
            check(False, "parite %d : statut %d" % (i, r.status_code))
        b = r.json()
        x = np.array([[pl["features"][c] for c in feats]], dtype=np.float64)
        ref = float(model.predict_proba(x)[0, 1])
        max_diff = max(max_diff, abs(b["fraud_probability"] - ref))
        same_decision = same_decision and (b["is_fraud"] == (ref >= thr))
    check(max_diff <= 1e-12, "parite : ecart maximal de probabilite API vs modele = %g" % max_diff)
    check(same_decision, "parite : decisions identiques sur 20 transactions")

    bad = make_payload(feats, 0, "bad-1")
    bad["features"].pop(feats[3])
    check(sess.post(a.url + "/predict", json=bad).status_code == 422, "entree incomplete rejetee (422)")
    bad = make_payload(feats, 0, "bad-2")
    bad["features"]["colonne_inconnue"] = 1.0
    check(sess.post(a.url + "/predict", json=bad).status_code == 422, "colonne inattendue rejetee (422)")

    for i in range(50):
        sess.post(a.url + "/predict", json=make_payload(feats, 1000 + i, "warm-%d" % i))
        valid_sent += 1
    client_ms, server_ms = [], []
    for i in range(a.n):
        pl = make_payload(feats, 5000 + i, "lat-%d" % i)
        t0 = time.perf_counter()
        r = sess.post(a.url + "/predict", json=pl)
        client_ms.append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()
        server_ms.append(r.json()["latency_ms"])
        valid_sent += 1

    result = {"n_requests": a.n, "client_ms": stats(client_ms), "server_ms": stats(server_ms),
              "over_50ms": int((np.array(client_ms) > 50).sum()), "parity_max_abs_diff": max_diff,
              "max_p95_ms": a.max_p95_ms}
    Path(a.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if a.count_file:
        Path(a.count_file).write_text(str(valid_sent), encoding="utf-8")

    c, s = result["client_ms"], result["server_ms"]
    md = ["### Latence de l'API (%d requetes sequentielles)" % a.n, "",
          "| | mediane (ms) | p95 (ms) | p99 (ms) | max (ms) |", "|---|---|---|---|---|",
          "| aller-retour client | %.2f | %.2f | %.2f | %.2f |" % (c["median"], c["p95"], c["p99"], c["max"]),
          "| traitement serveur | %.2f | %.2f | %.2f | %.2f |" % (s["median"], s["p95"], s["p99"], s["max"]), "",
          "Requetes > 50 ms : %d sur %d" % (result["over_50ms"], a.n)]
    print("\n".join(md))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            print("\n".join(md), file=f)

    check(c["p95"] <= a.max_p95_ms, "latence : p95 = %.2f ms (limite %.0f ms)" % (c["p95"], a.max_p95_ms))
    print("Test de fumee reussi.")


if __name__ == "__main__":
    main()
