# Dashboard de monitoring (plotly/dash) : lit les journaux de l'API et du flux simule
import json
import os
from pathlib import Path

import pandas as pd
from dash import Dash, Input, Output, dcc, html
from flask import jsonify

from dashboard import figures as F
from dashboard import metrics as M

REFRESH_MS = int(os.environ.get("REFRESH_MS", "5000"))
DEFAULT_WINDOW = "tout l'historique"
_cache = {}


def log_dir():
    return Path(os.environ.get("LOG_DIR", "logs"))


def _cached(path, loader):
    # recharge un journal seulement s'il a change (taille ou date de modification)
    p = Path(path)
    try:
        st = p.stat()
    except FileNotFoundError:
        return loader(path)
    key = (st.st_mtime_ns, st.st_size)
    hit = _cache.get(str(p))
    if hit and hit[0] == key:
        return hit[1]
    value = loader(path)
    _cache[str(p)] = (key, value)
    return value


def load_state(window_seconds=None):
    pred = _cached(log_dir() / "predictions.jsonl", M.load_predictions)
    labels = _cached(log_dir() / "stream.jsonl", M.load_labels)
    ref = pred["timestamp"].max() if not pred.empty else None
    pred_w = M.apply_window(pred, window_seconds, ref)
    joined = M.join_labels(pred_w, labels)
    return pred, pred_w, labels, joined


def read_stream_meta():
    p = log_dir() / "stream_meta.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def pct(x):
    return "—" if x is None else "%.1f %%" % (x * 100)


def card(title, value, sub="", color="#222"):
    return html.Div(
        style={"border": "1px solid #ddd", "borderRadius": "8px", "padding": "10px 14px", "minWidth": "180px",
               "flex": "1", "background": "#fafafa"},
        children=[html.Div(title, style={"fontSize": "12px", "color": "#666"}),
                  html.Div(value, style={"fontSize": "26px", "fontWeight": "bold", "color": color}),
                  html.Div(sub, style={"fontSize": "11px", "color": "#888"})],
    )


def make_banner(pred, labels, meta):
    notes = []
    if pred.empty:
        notes.append("Aucune prédiction dans predictions.jsonl pour l'instant.")
    if labels.empty:
        notes.append("Journal du flux (stream.jsonl) absent : les panneaux de qualité (précision, rappel, matrice, compromis) sont indisponibles.")
    if meta.get("fraud_rate") is not None:
        notes.append("Mode démonstration : fraudes sur-représentées (taux imposé %.1f %%). Les métriques ne représentent pas la prévalence réelle." % (100 * meta["fraud_rate"]))
    if not notes:
        return []
    return html.Div(style={"background": "#fff3cd", "border": "1px solid #ffe69c", "borderRadius": "6px", "padding": "8px 12px", "margin": "8px 0"},
                    children=[html.Div(n) for n in notes])


def alerts_rows(pred_w, joined, k=10):
    base = joined if not joined.empty else pred_w
    if base.empty:
        return []
    al = base[base["is_fraud"]].sort_values("timestamp", ascending=False).head(k)
    rows = []
    for _, r in al.iterrows():
        rows.append({
            "heure": r["timestamp"].strftime("%H:%M:%S"),
            "transaction": str(r["transaction_id"])[:8],
            "probabilité": round(float(r["fraud_probability"]), 4),
            "réalité": ("fraude" if r.get("true_label") == 1 else "normale") if "true_label" in al.columns and pd.notna(r.get("true_label")) else "inconnue",
            "marchand": r.get("merchant") if "merchant" in al.columns else None,
            "ville": r.get("city") if "city" in al.columns else None,
        })
    return rows


ALERT_COLS = ("heure", "transaction", "probabilité", "réalité", "marchand", "ville")


def alerts_table(rows):
    if not rows:
        return html.Div("Aucune alerte dans la fenêtre.", style={"color": "#666"})
    th = {"textAlign": "left", "borderBottom": "2px solid #ccc", "padding": "4px 10px"}
    td = {"borderBottom": "1px solid #eee", "padding": "4px 10px"}
    return html.Table(
        style={"borderCollapse": "collapse", "fontSize": "13px"},
        children=[html.Thead(html.Tr([html.Th(c, style=th) for c in ALERT_COLS])),
                  html.Tbody([html.Tr([html.Td("" if r[c] is None else str(r[c]), style=td) for c in ALERT_COLS]) for r in rows])],
    )


def build_view(window_key):
    seconds = M.WINDOWS.get(window_key)
    pred, pred_w, labels, joined = load_state(seconds)
    meta = read_stream_meta()
    ts = M.time_series(pred_w)
    thr = float(pred["threshold"].iloc[-1]) if not pred.empty else None

    n_w, n_all = len(pred_w), len(pred)
    n_alerts = int(pred_w["is_fraud"].sum()) if n_w else 0
    lat = M.latency_stats(pred_w["latency_ms"]) if n_w else None
    conf = M.confusion_counts(joined)
    qual = M.classification_metrics(conf)
    n_fraud_true = (conf["tp"] + conf["fn"]) if conf else 0

    lat_color = "#222" if lat is None else ("#198754" if lat["p95"] <= F.LAT_LIMIT_MS else "#dc3545")
    cards = [
        card("Transactions scorées", "%d" % n_w, "sur %d au total" % n_all),
        card("Alertes", "%d" % n_alerts, ("%.2f %% des transactions" % (100 * n_alerts / n_w)) if n_w else ""),
        card("Latence serveur p95", "—" if lat is None else "%.2f ms" % lat["p95"],
             "" if lat is None else "médiane %.2f | p99 %.2f | max %.2f (limite 50 ms)" % (lat["median"], lat["p99"], lat["max"]), lat_color),
        card("Précision", pct(qual["precision"]), "" if conf is None else "tp=%d fp=%d" % (conf["tp"], conf["fp"])),
        card("Rappel", pct(qual["recall"]), "" if conf is None else "fraudes réelles : %d (fn=%d)%s" % (n_fraud_true, conf["fn"], " — échantillon petit" if n_fraud_true < 30 else "")),
        card("F2", "—" if qual["f2"] is None else "%.3f" % qual["f2"], "pondère le rappel"),
    ]
    curve = M.pr_by_threshold(joined)
    current = M.point_at_threshold(joined, thr) if (thr is not None and not joined.empty) else None
    status = "Dernière prédiction : %s" % (pred["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S UTC") if not pred.empty else "aucune")
    return (
        make_banner(pred, labels, meta), cards,
        F.fig_volume(ts), F.fig_latency(ts), F.fig_proba(pred_w, joined, thr),
        F.fig_confusion(conf), F.fig_pr(curve, current, thr),
        alerts_table(alerts_rows(pred_w, joined)), status,
    )


app = Dash(__name__, title="Fraud detection - monitoring")
server = app.server

_row = {"display": "flex", "gap": "12px", "flexWrap": "wrap"}
app.layout = html.Div(
    style={"fontFamily": "sans-serif", "maxWidth": "1300px", "margin": "auto", "padding": "12px"},
    children=[
        html.H2("Détection de fraude bancaire : monitoring temps réel"),
        html.Div(id="banner"),
        html.Div(style={"display": "flex", "gap": "16px", "alignItems": "center"}, children=[
            html.Label("Fenêtre d'analyse :"),
            dcc.Dropdown(id="window", options=[{"label": k, "value": k} for k in M.WINDOWS], value=DEFAULT_WINDOW,
                         clearable=False, style={"width": "280px"}),
            html.Span(id="status", style={"color": "#666"}),
        ]),
        html.Div(id="kpi-cards", style={**_row, "margin": "14px 0"}),
        html.Div(style=_row, children=[dcc.Graph(id="fig-volume", style={"flex": "1", "minWidth": "420px"}),
                                       dcc.Graph(id="fig-latency", style={"flex": "1", "minWidth": "420px"})]),
        html.Div(style=_row, children=[dcc.Graph(id="fig-proba", style={"flex": "1", "minWidth": "420px"}),
                                       dcc.Graph(id="fig-confusion", style={"flex": "1", "minWidth": "420px"})]),
        dcc.Graph(id="fig-pr"),
        html.H4("Dernières alertes"),
        html.Div(id="alerts-table", style={"overflowX": "auto"}),
        dcc.Interval(id="refresh", interval=REFRESH_MS, n_intervals=0),
    ],
)


@app.callback(
    [Output("banner", "children"), Output("kpi-cards", "children"), Output("fig-volume", "figure"),
     Output("fig-latency", "figure"), Output("fig-proba", "figure"), Output("fig-confusion", "figure"),
     Output("fig-pr", "figure"), Output("alerts-table", "children"), Output("status", "children")],
    [Input("refresh", "n_intervals"), Input("window", "value")],
)
def update_dashboard(_n, window_key):
    return build_view(window_key)


@server.route("/summary")
def summary():
    pred = _cached(log_dir() / "predictions.jsonl", M.load_predictions)
    labels = _cached(log_dir() / "stream.jsonl", M.load_labels)
    joined = M.join_labels(pred, labels)
    lat = M.latency_stats(pred["latency_ms"]) if not pred.empty else None
    return jsonify({"n_predictions": int(len(pred)), "n_labels": int(len(labels)), "n_labeled": int(len(joined)), "latency_ms": lat})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8050"))
    (getattr(app, "run", None) or app.run_server)(host="0.0.0.0", port=port, debug=False)
