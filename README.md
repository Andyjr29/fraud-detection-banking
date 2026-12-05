# 🔒 Détection de Fraude Bancaire Temps Réel

[![CI](https://github.com/Andyjr29/fraud-detection-banking/actions/workflows/ci.yml/badge.svg)](https://github.com/Andyjr29/fraud-detection-banking/actions/workflows/ci.yml)

Détecter 95% des fraudes en < 50ms pour protéger 2M€ de pertes annuelles.

## 📊 Problématique Business
- **Contexte** : la banque subit 2M€ de pertes annuelles dues à la fraude.
- **Défi** : les transactions frauduleuses représentent 0.17% du volume mais 15% des pertes.
- **Objectif** : détecter 95% des fraudes en < 50ms par transaction.

## 🗂️ Dataset
- Source : Credit Card Fraud Detection - Kaggle (`mlg-ulb/creditcardfraud`)
- Cible : `Class` (0 = Normal, 1 = Fraude)
- Le dataset n'est pas versionné (`data/`).

## 🎯 Critères de réussite
| Métrique | Objectif |
|---|---|
| Precision | > 90% |
| Recall | > 95% |
| Latence API | < 50ms |
| F2-Score | > 0.90 |

## 🛠️ Stack
Python, pandas, numpy, scikit-learn, XGBoost, imbalanced-learn (SMOTE), FastAPI, uvicorn, Docker, plotly/dash, matplotlib.

## 📦 Structure
```
notebooks/   # EDA, modeling
src/         # Feature engineering, training, simulateur
api/         # FastAPI endpoints
monitoring/  # Dashboard plotly/dash
models/      # Modèles entraînés
data/        # Dataset (non versionné)
```

## 📈 Avancement
- [x] 00 - Setup Colab + GitHub + Kaggle
- [x] 01 - Cadrage et EDA
- [x] 02 - Doublons, decoupage et baselines
- [x] 03 - Feature engineering
- [x] 04 - XGBoost, SMOTE et modele final
- [x] 05 - Simulateur de transactions (rejeu + Faker)
- [x] 06 - API FastAPI (predict, health, journal) et mesure de latence
- [x] 07 - Docker et integration continue (GitHub Actions)
- [x] 08 - Dashboard de monitoring (plotly/dash)

## 🐳 Démarrage rapide (Docker)
```bash
docker compose up --build        # API sur http://localhost:8000
curl http://localhost:8000/health
```
- `POST /predict` : corps `{"transaction_id": "...", "features": {<30 colonnes de models/model_meta.json>}}`.
- Le seuil de décision et les colonnes sont lus dans `models/model_meta.json`.
- Les prédictions sont journalisées dans le volume `prediction_logs` (`/app/logs/predictions.jsonl`).
- La CI (GitHub Actions) construit l'image, la démarre et exécute `scripts/smoke_test.py` (parité avec le modèle, validation, latence).

## 📊 Dashboard de monitoring (plotly/dash)
```bash
docker compose up --build        # API : http://localhost:8000 | dashboard : http://localhost:8050
```
- Le dashboard lit `predictions.jsonl` (écrit par l'API) et, s'il existe, `stream.jsonl` (écrit par `scripts/run_stream.py`, avec la vraie étiquette).
- Panneaux : volume et alertes, latence serveur face à la limite de 50 ms, distribution des probabilités, matrice de confusion, précision / rappel / F2, compromis précision / rappel selon le seuil, dernières alertes.
- Sans `stream.jsonl`, les panneaux de qualité sont désactivés. Si le flux sur-représente les fraudes (mode démonstration), un bandeau le signale.
- Rejouer un flux (nécessite le dataset dans `data/`) : `python scripts/run_stream.py --n 2000 --tps 100 --log-dir logs`.
