"""Turns benchmark results (tests/.benchmarks/results.jsonl, written by
``pytest --benchmark``) into the tables of docs/performance.md.

Usage: python tests/bench_report.py [results.jsonl] > docs/performance-tables.md
The latest row of each (benchmark, setting) wins.
"""

import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).parent / ".benchmarks" / "results.jsonl"


def load(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            key = (r["benchmark"],) + tuple(str(r.get(k)) for k in
                                            ("task", "n", "model", "target", "method",
                                             "n_jobs", "kind"))
            rows[key] = r
    return list(rows.values())


def table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]
    return "\n".join(out)


def fmt(v, digits=3):
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        return f"{v:.{digits}f}" if abs(v) < 100 else f"{v:.0f}"
    return str(v)


def report(rows):
    parts = []
    machine = next((r["machine"] for r in rows), "")
    parts.append(f"Measured on: {machine}, Python {next((r['python'] for r in rows), '')}, "
                 f"fastchaid {next((r['fastchaid'] for r in rows), '')}.")
    base = [r for r in rows if r["benchmark"] == "baseline"]
    for task, title, cols in (
            ("clf", "Classification (default_12m), 100,000 test rows",
             ["auc", "logloss", "brier"]),
            ("risk", "Regression (risk_score), 100,000 test rows", ["r2", "rmse", "mae"]),
            ("reg", "Regression (lgd_pct; noise floor R2 about 0.986)", ["r2", "rmse"])):
        sel = sorted((r for r in base if r["task"] == task), key=lambda r: (r["n"],))
        if not sel:
            continue
        lines = [[f"{r['n']:,}", r["model"], fmt(r["fit_s"]), fmt(r["predict_s"])]
                 + [fmt(r.get(c), 4) for c in cols] + [r.get("leaves", "")] for r in sel]
        parts.append(f"### {title}\n\n" + table(
            ["Training rows", "Model", "Fit (s)", "Predict (s)"] + cols + ["Leaves"], lines))
    fit = [r for r in rows if r["benchmark"] == "fit"]
    if fit:
        lines = [[f"{r['n']:,}", r["target"], r["method"], r["n_jobs"], fmt(r["fit_s"]),
                  r["nodes"]] for r in sorted(fit, key=lambda r: (r["n"], r["target"],
                                                                    r["method"], r["n_jobs"]))]
        parts.append("### Single-tree fit by threads\n\n" + table(
            ["Rows", "Target", "Method", "n_jobs", "Fit (s)", "Nodes"], lines))
    ens = [r for r in rows if r["benchmark"] == "ensemble"]
    if ens:
        lines = [[r["kind"], r["trees"], f"{r['n']:,}", r["n_jobs"], fmt(r["fit_s"])]
                 for r in ens]
        parts.append("### Ensemble fit by threads\n\n" + table(
            ["Ensemble", "Trees", "Rows", "n_jobs", "Fit (s)"], lines))
    for r in rows:
        if r["benchmark"] == "predict":
            parts.append("### Prediction, 100,000 rows\n\n" + table(
                ["Model", "Seconds"],
                [["fastchaid tree (with encoding)", fmt(r["fastchaid_tree_s"], 4)],
                 ["fastchaid tree (routing only)", fmt(r["fastchaid_tree_routing_only_s"], 4)],
                 ["fastchaid bagging 100 (max_features=sqrt, feature_scope=node)",
                  fmt(r["fastchaid_bagging_sqrt_node100_s"], 4)],
                 ["sklearn tree", fmt(r["sklearn_tree_s"], 4)],
                 ["sklearn random forest, 100 trees", fmt(r["sklearn_forest100_s"], 4)]]))
    imp = [r for r in rows if r["benchmark"] == "importance"]
    if imp:
        parts.append("### Cost of the exact variance-based importance\n\n" + table(
            ["Rows", "Nodes", "Fit (s)", "of which importance (s)", "Share"],
            [[f"{r['n']:,}", r["nodes"], fmt(r["fit_s"]), fmt(r["importance_s"]),
              f"{100 * r['share']:.0f}%"] for r in imp]))
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    print(report(load(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)))
