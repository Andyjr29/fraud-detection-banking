# Figures plotly du dashboard
import plotly.graph_objects as go
from plotly.subplots import make_subplots

LAT_LIMIT_MS = 50
TEMPLATE = "plotly_white"


def empty_fig(message, height=340):
    fig = go.Figure()
    fig.update_layout(
        template=TEMPLATE, height=height,
        xaxis={"visible": False}, yaxis={"visible": False},
        annotations=[{"text": message, "x": 0.5, "y": 0.5, "xref": "paper", "yref": "paper", "showarrow": False,
                      "font": {"size": 14, "color": "#666"}}],
    )
    return fig


def fig_volume(ts):
    if ts.empty:
        return empty_fig("Aucune prédiction dans la fenêtre")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=ts["timestamp"], y=ts["n"], name="Transactions", opacity=0.6, secondary_y=False)
    fig.add_scatter(x=ts["timestamp"], y=ts["alerts"], name="Alertes", mode="lines+markers",
                    line={"color": "crimson"}, secondary_y=True)
    fig.update_yaxes(title_text="Transactions par tranche", secondary_y=False)
    fig.update_yaxes(title_text="Alertes par tranche", secondary_y=True, rangemode="tozero")
    fig.update_layout(template=TEMPLATE, height=340, title="Volume et alertes", legend={"orientation": "h"},
                      margin={"t": 50, "b": 30})
    return fig


def fig_latency(ts):
    if ts.empty:
        return empty_fig("Aucune prédiction dans la fenêtre")
    fig = go.Figure()
    for col, name in (("lat_median", "médiane"), ("lat_p95", "p95"), ("lat_p99", "p99")):
        fig.add_scatter(x=ts["timestamp"], y=ts[col], mode="lines+markers", name=name)
    fig.add_hline(y=LAT_LIMIT_MS, line_dash="dash", line_color="red", annotation_text="limite 50 ms")
    fig.update_layout(template=TEMPLATE, height=340, title="Latence de traitement côté serveur (ms)",
                      yaxis={"rangemode": "tozero", "title": "ms"}, legend={"orientation": "h"}, margin={"t": 50, "b": 30})
    return fig


def fig_proba(pred, joined, threshold):
    if pred.empty:
        return empty_fig("Aucune prédiction dans la fenêtre")
    fig = go.Figure()
    if not joined.empty:
        for lab, name, color in ((0, "Normale (réelle)", "#4c78a8"), (1, "Fraude (réelle)", "crimson")):
            sub = joined[joined["true_label"] == lab]["fraud_probability"]
            fig.add_histogram(x=sub, name=name, xbins={"start": 0, "end": 1, "size": 0.02}, marker_color=color, opacity=0.7)
        fig.update_layout(barmode="overlay")
    else:
        fig.add_histogram(x=pred["fraud_probability"], name="Prédictions", xbins={"start": 0, "end": 1, "size": 0.02})
    if threshold is not None:
        fig.add_vline(x=threshold, line_dash="dash", line_color="black", annotation_text="seuil %.3f" % threshold)
    fig.update_yaxes(type="log", title="transactions (échelle log)")
    fig.update_xaxes(title="probabilité de fraude", range=[0, 1])
    fig.update_layout(template=TEMPLATE, height=340, title="Distribution des probabilités",
                      legend={"orientation": "h"}, margin={"t": 50, "b": 30})
    return fig


def fig_confusion(c):
    if c is None:
        return empty_fig("Aucune étiquette connue : panneau indisponible")
    z = [[c["tn"], c["fp"]], [c["fn"], c["tp"]]]
    fig = go.Figure(go.Heatmap(z=z, x=["Prédit normal", "Prédit fraude"], y=["Réel normal", "Réel fraude"],
                               text=z, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_layout(template=TEMPLATE, height=340, title="Matrice de confusion (fenêtre)", margin={"t": 50, "b": 30})
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_pr(curve, current, threshold):
    if curve.empty:
        return empty_fig("Aucune fraude étiquetée dans la fenêtre : compromis précision / rappel indisponible", 380)
    fig = go.Figure()
    fig.add_scatter(x=curve["threshold"], y=curve["precision"], mode="lines", name="Précision")
    fig.add_scatter(x=curve["threshold"], y=curve["recall"], mode="lines", name="Rappel")
    fig.add_hline(y=0.90, line_dash="dot", line_color="grey", annotation_text="précision 90 %")
    fig.add_hline(y=0.95, line_dash="dot", line_color="darkorange", annotation_text="rappel 95 %")
    if threshold is not None:
        fig.add_vline(x=threshold, line_dash="dash", line_color="black", annotation_text="seuil actuel")
        if current and current.get("precision") is not None and current.get("recall") is not None:
            fig.add_scatter(x=[threshold, threshold], y=[current["precision"], current["recall"]], mode="markers",
                            marker={"size": 10, "color": "black"}, name="point de fonctionnement")
    fig.update_layout(template=TEMPLATE, height=380, title="Précision et rappel selon le seuil de décision",
                      xaxis={"title": "seuil", "range": [0, 1]}, yaxis={"title": "valeur", "range": [0, 1.02]},
                      legend={"orientation": "h"}, margin={"t": 50, "b": 30})
    return fig
