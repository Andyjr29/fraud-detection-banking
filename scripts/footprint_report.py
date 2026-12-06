# Empreinte des images Docker : taille, plus gros paquets, et test de fumee des images d'API
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def image_exists(tag):
    return sh(["docker", "image", "inspect", tag]).returncode == 0


def size_mb(tag):
    r = sh(["docker", "image", "inspect", "--format", "{{.Size}}", tag])
    return int(r.stdout.strip()) / 1e6


def parse_du(text):
    rows = []
    for line in text.splitlines():
        if "\t" in line:
            size, path = line.split("\t", 1)
            rows.append({"package": Path(path).name, "mib": int(size)})
    return rows


def top_packages(tag, n=10):
    cmd = "du -sm /usr/local/lib/python*/site-packages/* 2>/dev/null | sort -rn | head -%d" % n
    return parse_du(sh(["docker", "run", "--rm", "--entrypoint", "sh", tag, "-c", cmd]).stdout)


def smoke(tag, port):
    name = "fp-" + tag.replace(":", "-").replace("/", "-")
    sh(["docker", "rm", "-f", name])
    started = sh(["docker", "run", "-d", "--name", name, "-p", "%d:8000" % port, tag])
    if started.returncode != 0:
        return {"smoke_ok": False, "error": started.stderr[-300:]}
    out = ROOT / ("smoke_%s.json" % name)
    try:
        r = sh([sys.executable, str(ROOT / "scripts" / "smoke_test.py"), "--url", "http://localhost:%d" % port,
                "--n", "300", "--max-p95-ms", "50", "--out", str(out)])
        res = {"smoke_ok": r.returncode == 0, "tail": r.stdout[-400:]}
        if out.exists():
            d = json.loads(out.read_text(encoding="utf-8"))
            res.update({"median_ms": d["client_ms"]["median"], "p95_ms": d["client_ms"]["p95"],
                        "parity_max_abs_diff": d["parity_max_abs_diff"]})
        return res
    finally:
        sh(["docker", "rm", "-f", name])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="footprint.json")
    a = ap.parse_args()
    targets = [("api (reference)", "fp-api:ref", True), ("api (xgboost-cpu)", "fp-api:cpu", True),
               ("dashboard (reference)", "fp-dashboard:ref", False)]
    report = {"images": []}
    for i, (label, tag, is_api) in enumerate(targets):
        if not image_exists(tag):
            report["images"].append({"name": label, "tag": tag, "built": False})
            continue
        item = {"name": label, "tag": tag, "built": True, "size_mb": round(size_mb(tag), 1), "top_packages": top_packages(tag)}
        if is_api:
            item.update(smoke(tag, 8100 + i))
        report["images"].append(item)
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = ["### Empreinte des images", "", "| image | construite | taille (Mo) | test de fumee | ecart de parite | p95 (ms) |", "|---|---|---|---|---|---|"]
    for it in report["images"]:
        if not it["built"]:
            md.append("| %s | non | - | - | - | - |" % it["name"])
            continue
        md.append("| %s | oui | %.0f | %s | %s | %s |" % (
            it["name"], it["size_mb"], {True: "reussi", False: "echec"}.get(it.get("smoke_ok"), "-"),
            "%g" % it["parity_max_abs_diff"] if "parity_max_abs_diff" in it else "-",
            "%.2f" % it["p95_ms"] if "p95_ms" in it else "-"))
    for it in report["images"]:
        if it.get("built"):
            md += ["", "Plus gros paquets de %s (Mio) : " % it["name"] + ", ".join("%s %d" % (p["package"], p["mib"]) for p in it["top_packages"][:8])]
    print("\n".join(md))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            print("\n".join(md), file=f)


if __name__ == "__main__":
    main()
