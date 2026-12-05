# Contrat des événements (simulateur -> API / dashboard)

## Événement émis par le simulateur (une ligne JSONL)
| Champ | Type | Description |
|---|---|---|
| `transaction_id` | string (UUID) | identifiant unique, reproductible avec la graine |
| `sequence` | int | numéro d'ordre dans le flux, à partir de 1 |
| `timestamp` | string (ISO 8601, UTC) | heure d'émission de l'événement |
| `features` | objet | les 30 colonnes du modèle, dans l'ordre de `models/model_meta.json` |
| `metadata` | objet | métadonnées fictives (Faker) : `card_holder`, `card_last4`, `merchant`, `city`, `country`. Jamais utilisées par le modèle |
| `true_label` | int (0 ou 1) | vérité terrain, **réservée au dashboard** |
| `source_index` | int | index de la ligne rejouée dans le jeu de test |

## Message envoyé à l'API (`to_api_payload`)
| Champ | Type | Description |
|---|---|---|
| `transaction_id` | string | identifiant de l'événement |
| `features` | objet | exactement les 30 colonnes : Time, V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20, V21, V22, V23, V24, V25, V26, V27, V28, Amount |

L'API ne reçoit ni `true_label` ni `metadata`.

## Remarques
- `Time` et les autres features sont les valeurs d'origine du dataset (rejeu) : `Time` n'est pas l'heure d'émission.
- Mode `fraud_rate` : sur-représente les fraudes pour une démonstration ; à ne pas utiliser pour mesurer des performances.
- Seuil de décision du modèle : défini dans `models/model_meta.json`.
