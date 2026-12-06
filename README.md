# 🔒 Détection de fraude bancaire en temps réel

[![CI](https://github.com/Andyjr29/fraud-detection-banking/actions/workflows/ci.yml/badge.svg)](https://github.com/Andyjr29/fraud-detection-banking/actions/workflows/ci.yml)

Système complet de détection de fraude sur des transactions par carte bancaire : un modèle **XGBoost** (gestion du déséquilibre testée avec **SMOTE**), une **API FastAPI**, un **simulateur de flux** (rejeu + Faker), un **dashboard de monitoring plotly/dash**, le tout **containerisé avec Docker** et **testé automatiquement** par GitHub Actions.

> Contexte du sujet : la banque subit 2 M€ de pertes annuelles dues à la fraude ; les transactions frauduleuses représentent 0,17 % du volume mais 15 % des pertes. Ces chiffres sont ceux de l'énoncé : ce projet ne les a pas vérifiés.

## 📌 Résumé

- **Precision de 92,31 % sur le test** (intervalle de confiance à 95 % : [0,842 ; 0,964]), avec un **rappel de 75,79 %** : le modèle déclenche peu de fausses alertes mais manque environ une fraude sur quatre.
- **Latence** : l'API répond en **4,80 ms au p95** dans son conteneur (500 requêtes séquentielles sur un runner GitHub Actions), très en dessous de la limite de 50 ms.
- **Docker et CI** : l'image de l'API et celle du dashboard sont construites, démarrées et testées à chaque `push` (parité exacte avec le modèle, utilisateur non root, journal des prédictions, latence).
- **Objectifs non atteints** : Recall > 95 % et F2 > 0,90 (objectifs du sujet initial). Avec Precision ≥ 90 % imposée, le rappel reste entre 81,75 % et 82,54 % en validation croisée pour tous les modèles testés.
- **SMOTE n'a pas apporté de gain démontré** : l'avantage observé en validation croisée ne se retrouve pas sur le test.

## 🎯 Critères de réussite

| Critère | Objectif | Résultat | Statut |
|---|---|---|---|
| Precision | > 90 % | 92,31 % sur le test (IC 95 % [0,842 ; 0,964]) ; 90,09 % en validation croisée | ✅ atteint (la borne basse de l'intervalle est sous 90 %) |
| Latence par prédiction via l'API | < 50 ms | conteneur : médiane 1,39 ms, p95 4,80 ms, p99 7,09 ms, max 12,45 ms ; 0 requête sur 500 au-dessus de 50 ms | ✅ en régime nominal |
| Containerisation Docker complète | oui | API et dashboard dans `docker-compose.yml`, construits et testés en CI | ✅ atteint |
| Recall | > 95 % (sujet initial) | 75,79 % sur le test (IC 95 % [0,663 ; 0,833]) | ❌ non atteint |
| F2-Score | > 0,90 (sujet initial) | 0,7860 sur le test | ❌ non atteint |

Le jeu de test ne contient que **95 fraudes** : un écart d'une fraude déplace le rappel d'environ 1 point, d'où les intervalles de confiance larges.

## ေေ Livrables

| Livrable | Où |
|---|---|
| Simulateur de transactions avec Faker (flux temps réel) | `src/simulator.py`, `scripts/run_stream.py`, `docs/event_schema.md` |
| Feature engineering avec pandas et numpy | `src/features.py` (étude d'ablation : aucune feature retenue, voir plus bas) |
| Modèle XGBoost avec gestion du déséquilibre (SMOTE) | `models/xgb_fraud.json`, `models/model_meta.json`, notebook `04` |
| API REST FastAPI avec prédictions temps réel | `api/main.py` |
| Dashboard de monitoring plotly/dash | `dashboard/` |
| Containerisation Docker | `Dockerfile`, `Dockerfile.dashboard`, `docker-compose.yml` |
| Intégration continue | `.github/workflows/ci.yml` |

## ᝗᝗ Architecture

```mermaid
flowchart LR
    S["Simulateur<br/>(rejeu du jeu de test + Faker)"] -->|"POST /predict<br/>transaction_id + 30 features"| A["API FastAPI<br/>XGBoost + seuil"]
    A -->|"predictions.jsonl"| V[("Volume de journaux")]
    S -->|"stream.jsonl<br/>(vraies étiquettes)"| V
    V --> D["Dashboard plotly/dash"]
```

- Le modèle n'est chargé qu'une fois, au démarrage ; le **seuil de décision** est lu dans `models/model_meta.json`.
- L'API **rejette** (422) toute entrée dont l'ensemble de colonnes n'est pas exactement celui du modèle.
- La vraie étiquette n'est **jamais** envoyée à l'API : elle sert uniquement au dashboard.
- Dans Docker, les panneaux de qualité du dashboard (précision, rappel, matrice, compromis) ne sont disponibles que si `stream.jsonl` est présent dans le volume ; le simulateur a besoin du dataset, que l'image n'embarque pas.

## ᝂᝂ Données

- Source : [Credit Card Fraud Detection (Kaggle, `mlg-ulb/creditcardfraud`)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Le dataset n'est **pas redistribué** dans ce dépôt (voir la page Kaggle pour sa licence et sa citation).
- 284 807 transactions ; variables : `Time`, `V1` à `V28` (composantes PCA anonymisées), `Amount` ; cible `Class`.
- **492 fraudes (0,1727 %)** : déséquilibre d'environ 578 transactions normales pour 1 fraude.
- **1 081 doublons exacts** (1 062 normales et 19 fraudes), supprimés avant le découpage pour éviter qu'une même ligne soit dans le train et dans le test. Il reste 283 726 lignes dont 473 fraudes (0,1667 %).
- Découpage aléatoire **stratifié 80 / 20** (graine 42) : entraînement 226 980 lignes (378 fraudes) ; test 56 746 lignes (95 fraudes).

## 📈 Résultats détaillés

### Modèles de référence (étape 2, sans SMOTE) et modèle final, sur le test

| Modèle | Seuil | Precision | Recall | F2 | PR-AUC | Faux positifs | Fraudes manquées |
|---|---|---|---|---|---|---|---|
| LogReg pondérée | 0,5000 | 0,0562 | 0,8737 | 0,2236 | 0,6719 | 1 393 | 12 |
| XGBoost pondéré | 0,6878 | 0,9605 | 0,7684 | 0,8004 | 0,8143 | 3 | 22 |
| **Final : réglé (SMOTE 0,1)** | 0,6973 | 0,9231 | 0,7579 | 0,7860 | 0,8151 | 6 | 23 |

- Le seuil de chaque modèle est fixé **en validation croisée sur le train** (maximiser le rappel sous Precision ≥ 90 %), jamais sur le test, qui n'est utilisé qu'une fois.
- La régression logistique n'atteint aucun seuil à Precision ≥ 90 % en validation croisée : le seuil par défaut (0,5) est utilisé, d'où une précision très basse.
- Le ROC-AUC masque les écarts à ce niveau de déséquilibre : les modèles sont comparés sur le **PR-AUC**.
- Le modèle final (XGBoost, SMOTE à 0,1, hyperparamètres réglés) a été retenu par une règle fixée avant de regarder le test (meilleur PR-AUC moyen par pli). **Sur le test, il n'est pas meilleur que la référence** : 0,8151 contre 0,8143 de PR-AUC, 23 contre 22 fraudes manquées, 6 contre 3 faux positifs. Ces écarts sont très inférieurs aux intervalles de confiance.

| Intervalles de confiance à 95 % (test) | Precision | Recall |
|---|---|---|
| Référence | [0,890 ; 0,986] | [0,674 ; 0,842] |
| Final | [0,842 ; 0,964] | [0,663 ; 0,833] |

### SMOTE et réglage : comparaison en validation croisée (5 plis, train)

| Variante | PR-AUC moyen par pli | Gain vs référence | Plis améliorés (sur 5) | Recall à Precision ≥ 90 % |
|---|---|---|---|---|
| référence | 0,8443 | - | - | 0,8254 |
| SMOTE 0,1 | 0,8508 | +0,0065 | 4 | 0,8254 |
| SMOTE 1,0 | 0,8448 | +0,0005 | 2 | 0,8201 |
| SMOTE 0,1 + pondération | 0,8507 | +0,0064 | 4 | 0,8228 |
| réglé (SMOTE 0,1) | 0,8574 | +0,0131 | 4 | 0,8175 |

Les gains sont du même ordre que l'écart-type de la différence entre plis : ils ne sont pas distinguables du bruit avec 378 fraudes dans le train. Le résultat « réglé » est de plus le meilleur de 20 essais évalués sur les mêmes plis, donc optimiste.

### Feature engineering (étape 3) : aucune feature retenue

| Configuration | PR-AUC moyen par pli | Gain moyen | Plis améliorés (sur 5) | Recall à Precision ≥ 90 % |
|---|---|---|---|---|
| référence | 0,8443 | - | - | 0,8254 |
| + hour | 0,8398 | -0,0045 | 2 | 0,8122 |
| + log_amount | 0,8443 | ≈ 0 | 0 | 0,8254 |
| + amount_flags | 0,8443 | ≈ 0 | 0 | 0,8254 |
| + delta_prev | 0,8470 | +0,0027 | 4 | 0,8122 |
| toutes les features | 0,8454 | +0,0011 | 3 | 0,8122 |

`log_amount` donne exactement le résultat de la référence (les arbres de décision sont invariants aux transformations monotones), `amount_flags` n'apporte rien, et `delta_prev` (écart avec la transaction précédente), la seule piste, n'est pas distinguable du bruit : elle aurait en plus obligé l'API à mémoriser la dernière transaction. Le modèle utilise donc les 30 colonnes d'origine.

### Latence de l'API

| Mesure | Médiane | p95 | p99 | Max |
|---|---|---|---|---|
| Conteneur (CI GitHub Actions), aller-retour client | 1,39 | 4,80 | 7,09 | 12,45 |
| Conteneur (CI), traitement serveur | 0,30 | 1,84 | 4,14 | 7,81 |
| Colab, séquentiel (3 000 requêtes), aller-retour client | 3,52 | 5,15 | 6,53 | 14,06 |

*(en ms ; 500 requêtes séquentielles pour le conteneur)*

Latence à cadence fixe dans Colab (1 500 requêtes par cadence, API sur `localhost`, un seul worker) :

| Cadence cible (tps) | Cadence obtenue | Médiane (ms) | p95 (ms) | p99 (ms) | Max (ms) | Requêtes > 50 ms |
|---|---|---|---|---|---|---|
| 50 | 50,0 | 4,05 | 5,62 | 7,41 | 9,52 | 0 |
| 100 | 100,0 | 3,93 | 5,29 | 6,97 | 9,57 | 0 |
| 200 | 199,7 | 3,69 | 14,81 | 37,35 | 57,78 | 2 |
| 400 | 384,0 | 79,13 | 101,97 | 114,83 | 147,63 | 1 344 |

- Jusqu'à 100 tps, la latence reste très en dessous de 50 ms. À 200 tps, 99 % des requêtes sont sous 37,35 ms mais 2 sur 1 500 dépassent 50 ms : le critère tient en percentile 99, pas pour 100 % des requêtes. À 400 tps, le serveur ne suit plus (cadence obtenue 384,0 tps, médiane 79,13 ms).
- Capacité maximale mesurée avec un seul worker : **372 requêtes par seconde** (56 746 requêtes en 153 s avec 16 clients sans pause ; 12 572 d'entre elles ont dépassé 50 ms en aller-retour, car elles faisaient la queue).
- Pour situer l'ordre de grandeur : le dataset compte 284 807 transactions sur 2 jours (énoncé), soit environ 1,6 transaction par seconde en moyenne.
- Ces mesures sont celles d'une API sur `localhost` : elles n'incluent pas de réseau réel. Les mesures dans Colab varient d'une exécution à l'autre ; elles ne sont pas directement comparables à celles du runner GitHub.

### Parité et intégrité de l'API

En passant les 56 746 transactions du test à travers l'API (16 clients simultanés), les probabilités et décisions sont **identiques au modèle hors API** (écart maximal 0,0) et reproduisent exactement les métriques de l'étape 4. Le journal contient une ligne par requête valide.

### Dashboard

Le dashboard (volume et alertes, latence serveur, distribution des scores, matrice de confusion, précision / rappel / F2, compromis précision / rappel selon le seuil, dernières alertes) est recoupé avec un calcul indépendant (scikit-learn) : résultats identiques à 1e-12 près. La démonstration (`reports/figures/08_dashboard_demo.html`) utilise un flux qui **sur-représente les fraudes** (2 % au lieu de 0,17 %) : ses métriques illustrent le fonctionnement du dashboard et ne représentent pas les performances du modèle ; un bandeau le signale dans l'application.

## 📈 Résultats détaillés

### Modèles de référence (étape 2, sans SMOTE) et modèle final, sur le test

| Modèle | Seuil | Precision | Recall | F2 | PR-AUC | Faux positifs | Fraudes manquées |
|---|---|---|---|---|---|---|---|
| LogReg pondérée | 0,5000 | 0,0562 | 0,8737 | 0,2236 | 0,6719 | 1 393 | 12 |
| XGBoost pondéré | 0,6878 | 0,9605 | 0,7684 | 0,8004 | 0,8143 | 3 | 22 |
| **Final : réglé (SMOTE 0,1)** | 0,6973 | 0,9231 | 0,7579 | 0,7860 | 0,8151 | 6 | 23 |

- Le seuil de chaque modèle est fixé **en validation croisée sur le train** (maximiser le rappel sous Precision ≥ 90 %), jamais sur le test, qui n'est utilisé qu'une fois.
- La régression logistique n'atteint aucun seuil à Precision ≥ 90 % en validation croisée : le seuil par défaut (0,5) est utilisé, d'où une précision très basse.
- Le ROC-AUC masque les écarts à ce niveau de déséquilibre : les modèles sont comparés sur le **PR-AUC**.
- Le modèle final (XGBoost, SMOTE à 0,1, hyperparamètres réglés) a été retenu par une règle fixée avant de regarder le test (meilleur PR-AUC moyen par pli). **Sur le test, il n'est pas meilleur que la référence** : 0,8151 contre 0,8143 de PR-AUC, 23 contre 22 fraudes manquées, 6 contre 3 faux positifs. Ces écarts sont très inférieurs aux intervalles de confiance.

| Intervalles de confiance à 95 % (test) | Precision | Recall |
|---|---|---|
| Référence | [0,890 ; 0,986] | [0,674 ; 0,842] |
| Final | [0,842 ; 0,964] | [0,663 ; 0,833] |

### SMOTE et réglage : comparaison en validation croisée (5 plis, train)

| Variante | PR-AUC moyen par pli | Gain vs référence | Plis améliorés (sur 5) | Recall à Precision ≥ 90 % |
|---|---|---|---|---|
| référence | 0,8443 | - | - | 0,8254 |
| SMOTE 0,1 | 0,8508 | +0,0065 | 4 | 0,8254 |
| SMOTE 1,0 | 0,8448 | +0,0005 | 2 | 0,8201 |
| SMOTE 0,1 + pondération | 0,8507 | +0,0064 | 4 | 0,8228 |
| réglé (SMOTE 0,1) | 0,8574 | +0,0131 | 4 | 0,8175 |

Les gains sont du même ordre que l'écart-type de la différence entre plis : ils ne sont pas dinstinguables du bruit avec 378 fraudes dans le train. Le résultat « réglé » est de plus le meilleur de 20 essais évalués sur les mêmes plis, donc optimiste.

### Feature engineering (étape 3) : aucune feature retenue

| Configuration | PR-AUC moyen par pli | Gain moyen | Plis améliorés (sur 5) | Recall à Precision ≥ 90 % |
|---|---|---|---|---|
| référence | 0,8443 | - | - | 0,8254 |
| + hour | 0,8398 | -0,0045 | 2 | 0,8122 |
| + log_amount | 0,8443 | ≈ 0 | 0 | 0,8254 |
| + amount_flags | 0,8443 | ≈ 0 | 0 | 0,8254 |
| + delta_prev | 0,8470 | +0,0027 | 4 | 0,8122 |
| toutes les features | 0,8454 | +0,0011 | 3 | 0,8122 |

`log_amount` donne exactement le résultat de la référence (les arbres de décision sont invariants aux transformations monotones), `amount_flags` n'apporte rien, et `delta_prev` (écart avec la transaction précédente), la seule piste, n'est pas distinguable du bruit : elle aurait en plus obligé l'API à mémoriser la dernière transaction. Le modèle utilise donc les 30 colonnes d'origine.

### Latence de l'API

| Mesure | Médiane | p95 | p99 | Max |
|---|---|---|---|---|
| Conteneur (CI GitHub Actions), aller-retour client | 1,39 | 4,80 | 7,09 | 12,45 |
| Conteneur (CI), traitement serveur | 0,30 | 1,84 | 4,14 | 7,81 |
| Colab, séquentiel (3 000 requêtes), aller-retour client | 3,52 | 5,15 | 6,53 | 14,06 |

*(en ms ; 500 requêtes séquentielles pour le conteneur)*

Latence à cadence fixe dans Colab (1 500 requêtes par cadence, API sur `localhost`, un seul worker) :

| Cadence cible (tps) | Cadence obtenue | Médiane (ms) | p95 (ms) | p99 (ms) | Max (ms) | Requêtes > 50 ms |
|---|---|---|---|---|---|---|
| 50 | 50,0 | 4,05 | 5,62 | 7,41 | 9,52 | 0 |
| 100 | 100,0 | 3,93 | 5,29 | 6,97 | 9,57 | 0 |
| 200 | 199,7 | 3,69 | 14,81 | 37,35 | 57,78 | 2 |
| 400 | 384,0 | 79,13 | 101,97 | 114,83 | 147,63 | 1 344 |

- Jusqu'à 100 tps, la latence reste très en dessous de 50 ms. À 200 tps, 99 % des requêtes sont sous 37,35 ms mais 2 sur 1 500 dépassent 50 ms : le critère tient en percentile 99, pas pour 100 % des requêtes. À 400 tps, le serveur ne suit plus (cadence obtenue 384,0 tps, médiane 79,13 ms).
- Capacité maximale mesurée avec un seul worker : **372 requêtes par seconde** (56 746 requêtes en 153 s avec 16 clients sans pause ; 12 572 d'entre elles ont dépassé 50 ms en aller-retour, car elles faisaient la queue).
- Pour situer l'ordre de grandeur : le dataset compte 284 807 transactions sur 2 jours (énoncé), soit environ 1,6 transaction par seconde en moyenne.
- Ces mesures sont celles d'une API sur `localhost` : elles n'incluent pas de réseau réel. Les mesures dans Colab varient d'une exécution à l'autre ; elles ne sont pas directement comparables à celles du runner GitHub.

### Parité et intégrité de l'API

En passant les 56 746 transactions du test à travers l'API (16 clients simultanés), les probabilités et décisions sont **identiques au modèle hors API** (écart maximal 0,0) et reproduisent exactement les métriques de l'étape 4. Le journal contient une ligne par requête valide.

### Dashboard

Le dashboard (volume et alertes, latence serveur, distribution des scores, matrice de confusion, précision / rappel / F2, compromis précision / rappel selon le seuil, dernières alertes) est recoupé avec un calcul indépendant (scikit-learn) : résultats identiques à 1e-12 près. La démonstration (`reports/figures/08_dashboard_demo.html`) utilise un flux qui **sur-représente les fraudes** (2 % au lieu de 0,17 %) : ses métriques illustrent le fonctionnement du dashboard et ne représentent pas les performances du modèle ; un bandeau le signale dans l'application.

### Empreinte des images Docker (mesurée en CI)

| Image | Taille | Test de fumée | Écart de parité | p95 (ms) |
|---|---|---|---|---|
| api (reference) | 397 Mo | réussi | 0 | 2,19 |
| api (xgboost-cpu) | 139 Mo | réussi | 0 | 2,19 |
| dashboard (reference) | 126 Mo | - | - | - |

Plus gros paquets installés :

- api (reference) : nvidia 205 Mio, scipy 109 Mio, xgboost 85 Mio, sklearn 56 Mio, numpy 42 Mio
- api (xgboost-cpu) : scipy 109 Mio, sklearn 56 Mio, numpy 42 Mio, scipy.libs 30 Mio, numpy.libs 28 Mio
- dashboard (reference) : plotly 184 Mio, pandas 75 Mio, numpy 42 Mio, dash 42 Mio, numpy.libs 28 Mio

## ⚠️ Limites et pistes d'amélioration

- **Rappel et F2 sous les objectifs initiaux** : avec Precision ≥ 90 % imposée, aucun modèle testé n'approche 95 % de rappel (maximum observé en validation croisée : 82,54 %). Sur le flux de démonstration (non représentatif), atteindre 95 % de rappel fait chuter la précision à environ 10,2 % ; à prévalence réelle, elle serait encore plus basse. Le compromis se règle par le seuil de décision, que le dashboard rend visible.
- **Petit nombre de fraudes** (95 dans le test) : toutes les métriques sur le test sont entourées d'une forte incertitude.
- **Pas d'identifiant client** : pas de features par utilisateur ; les seules features construites (heure, montant, écart de temps) n'ont pas apporté de gain démontré.
- **SMOTE** : pas de gain démontré sur le test. Pistes : réglage plus large avec validation croisée répétée, seuil adapté à un coût métier (coût d'une fraude manquée contre coût d'une fausse alerte), autres techniques de pondération.
- **Latence mesurée en local** (loopback) : une mesure sous réseau réel et avec plusieurs workers reste à faire ; un seul worker sature autour de 372 requêtes par seconde.
- **Images Docker** (mesurées en CI) : API 397 Mo, dashboard 126 Mo. Variante allégée de l'API avec `xgboost-cpu` : 139 Mo, test de fumée réussi, écart de parité 0 ; non adoptée (voir `Dockerfile.cpu`).
- **Dashboard dans Docker** : les panneaux de qualité demandent un `stream.jsonl` dans le volume (pas de service simulateur dans le compose).
- **CI** : actions GitHub mises à jour vers leurs dernières versions publiées (`checkout v7`, `setup-python v7`, `upload-artifact v7`) ; CI verte ; avertissements Node.js restants : 0. Les workflows déclarent des permissions minimales (`contents: read`), ce qui corrige l'alerte CodeQL « Workflow does not contain permissions ».
- Hors périmètre volontaire : pas de cache Redis (chaque transaction est unique, un cache n'accélérerait rien), pas d'authentification de l'API, pas de supervision d'une dérive des données.

## 🧱 Structure du dépôt

```
fraud-detection-banking/
├── notebooks/            # 01 à 09 : démarche complète, avec résultats et analyses
├── src/                  # data.py (découpage), evaluation.py (métriques), features.py, simulator.py
├── api/                  # API FastAPI + requirements figés
├── dashboard/            # dashboard plotly/dash (métriques, figures, application)
├── scripts/              # smoke_test.py, run_stream.py, dashboard_check.py
├── tests/                # tests de l'API, du simulateur et du dashboard
├── models/               # modèle XGBoost (JSON) et métadonnées (colonnes, seuil)
├── reports/              # résultats (CSV) et figures
├── docs/                 # contrat des événements
├── Dockerfile            # image de l'API
├── Dockerfile.cpu        # variante allégée de l'API (xgboost-cpu), mesurée en CI
├── Dockerfile.dashboard  # image du dashboard
├── docker-compose.yml
├── LICENSE               # licence MIT
└── .github/workflows/    # ci.yml (tests + Docker) et footprint.yml (empreinte des images)
```

## 🚀 Démarrage rapide

### Avec Docker
```bash
docker compose up --build        # API : http://localhost:8000 | dashboard : http://localhost:8050
curl http://localhost:8000/health
```
`POST /predict` attend `{"transaction_id": "...", "features": { ...les 30 colonnes de models/model_meta.json... }}` et renvoie la probabilité de fraude, la décision (`is_fraud`), le seuil utilisé et le temps de traitement. Le schéma complet est dans `docs/event_schema.md`.

### Rejouer un flux (nécessite le dataset dans `data/`)
```bash
python scripts/run_stream.py --n 2000 --tps 100 --log-dir logs
```

### Tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q              # 27 tests : API, simulateur, dashboard
python scripts/smoke_test.py --url http://localhost:8000   # contre une API démarrée
```

### Reproduire l'étude (Google Colab)
Les notebooks `00` à `08` se lancent dans l'ordre depuis Colab. Ils attendent trois secrets Colab : `GITHUB_TOKEN`, `KAGGLE_USERNAME` et `KAGGLE_KEY` (le token GitHub a besoin des permissions *Contents* et *Workflows* en lecture-écriture, et *Actions* en lecture).

| Notebook | Contenu |
|---|---|
| `01_cadrage_et_eda` | analyse exploratoire |
| `02_split_et_baselines` | doublons, découpage stratifié, modèles de référence |
| `03_feature_engineering` | étude d'ablation des features |
| `04_xgboost_smote` | SMOTE, réglage, seuil, évaluation finale, sauvegarde du modèle |
| `05_simulateur_transactions` | simulateur et contrat d'événement |
| `06_api_fastapi` | API, tests, latence |
| `07_docker_et_ci` | Docker et GitHub Actions |
| `08_dashboard_plotly_dash` | dashboard, conteneur et contrôle en CI |
| `09_finalisation` | contrôle des livrables et génération de ce README |

Versions : Python 3.13 (images), fastapi==0.141.1, uvicorn==0.54.0, pydantic==2.14.4, xgboost==3.4.1, numpy==2.4.6, scikit-learn==1.6.1.

CI relevée à la fin des étapes 7 et 8 : exécutions `47525157594` et `47554763289`, toutes réussies.

## 👤 Auteur

**Anderson SIMO**

* GitHub : [@Andyjr29](https://github.com/Andyjr29)
* LinkedIn : [Anderson SIMO](https://www.linkedin.com/in/anderson-simo-987b7a227/)

## 📄 Licence

Le code de ce dépôt est distribué sous licence **MIT** (voir [LICENSE](LICENSE)). Le dataset Kaggle n'est pas couvert par cette licence : il n'est pas redistribué ici et reste soumis aux conditions indiquées sur sa page Kaggle.
