# Verifie le dashboard demarre : pages, composants, callback et coherence avec le journal de l'API
import argparse
import json
import sys
import time
from pathlib import Path

import requests

EXPECTED_IDS = ["banner", "kpi-cards", "window", "refresh", "fig-volume", "fig-latency", "fig-proba",
                "fig-confusion", "fig-pr", "alerts-table"]


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        sys.exit(1)


def find_ids(node, found):
    if isinstance(node, dict):
        props = node.get("props", {})
        if "id" in props:
            found[props["id"]] = props
        for v in props.values():
            find_ids(v, found)
    elif isinstance(node, list):
        for v in node:
            find_ids(v, found)


def wait(url, timeout=60):
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        try:
            if requests.get(url + "/summary", timeout=2).status_code == 200:
                return
        except requests.exceptions.RequestException as e:
            last = e
        time.sleep(1)
    sys.exit("dashboard injoignable : %s" % last)


def parse_outputs(output):
    # "..a.prop...b.prop.." -> [{"id": "a", "property": "prop"}, ...] ; "a.prop" pour une sortie unique
    parts = output.strip(".").split("...") if output.startswith("..") else [output]
    return [{"id": p.rsplit(".", 1)[0], "property": p.rsplit(".", 1)[1]} for p in parts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8050")
    ap.add_argument("--count-file", default=None)
    a = ap.parse_args()

    wait(a.url)
    r = requests.get(a.url + "/")
    check(r.status_code == 200, "page d'accueil : statut 200")

    layout = requests.get(a.url + "/_dash-layout").json()
    ids = {}
    find_ids(layout, ids)
    missing = [i for i in EXPECTED_IDS if i not in ids]
    check(not missing, "composants attendus presents (manquants : %s)" % missing)

    deps = requests.get(a.url + "/_dash-dependencies").json()
    check(len(deps) >= 1, "%d callback(s) declare(s)" % len(deps))
    dep = deps[0]
    inputs = []
    for i in dep["inputs"]:
        value = ids[i["id"]].get(i["property"])
        if i["id"] == "refresh":
            value = 1
        inputs.append({"id": i["id"], "property": i["property"], "value": value})
    body = {"output": dep["output"], "outputs": parse_outputs(dep["output"]), "inputs": inputs,
            "changedPropIds": [inputs[0]["id"] + "." + inputs[0]["property"]]}
    resp = requests.post(a.url + "/_dash-update-component", json=body)
    check(resp.status_code == 200, "callback : statut %d" % resp.status_code)
    payload = resp.json()["response"]
    check(set(payload) == {o["id"] for o in body["outputs"]}, "callback : toutes les sorties renvoyees")
    check(len(payload["fig-volume"]["figure"]["data"]) >= 1 or payload["fig-volume"]["figure"]["layout"].get("annotations"),
          "callback : figure du volume non vide")

    s = requests.get(a.url + "/summary").json()
    print("summary :", json.dumps(s))
    if a.count_file:
        expected = int(Path(a.count_file).read_text().strip())
        check(s["n_predictions"] == expected, "predictions lues par le dashboard = requetes valides envoyees (%d)" % expected)
    print("Controle du dashboard reussi.")


if __name__ == "__main__":
    main()
