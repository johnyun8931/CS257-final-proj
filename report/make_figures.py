"""Generate the report's data figures (PNG) from the committed results JSONs.

Reads docs/{week4,week5,week6}-results.json and writes report/figures/*.png.
Pure matplotlib; no network, no DB. Run:

    python report/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ACTIONS = ["CREATE", "NO-OP", "KEEP", "DROP"]
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "savefig.bbox": "tight"})


def _load(name):
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def fig_accuracy_bar(w4):
    """macro-F1 of every method (accuracy dimension)."""
    methods = ["no_index", "rule_based", "random_forest", "xgboost"]
    labels = ["No-Index", "Rule-Based", "Random Forest", "XGBoost"]
    vals = [w4["baselines"]["no_index"]["macro_f1"],
            w4["baselines"]["rule_based"]["macro_f1"],
            w4["models"]["random_forest"]["holdout_variance"]["macro_f1_mean"],
            w4["models"]["xgboost"]["holdout_variance"]["macro_f1_mean"]]
    errs = [0, 0,
            w4["models"]["random_forest"]["holdout_variance"]["macro_f1_std"],
            w4["models"]["xgboost"]["holdout_variance"]["macro_f1_std"]]
    colors = ["#999999", "#d08770", "#5e81ac", "#a3be8c"]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.bar(labels, vals, yerr=errs, capsize=4, color=colors)
    ax.axhline(vals[1], ls="--", lw=0.8, color="#d08770",
               label=f"rule-based bar = {vals[1]:.3f}")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylabel("macro-F1 (held-out mix)")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=7)
    fig.savefig(FIG / "accuracy_macrof1.png")
    plt.close(fig)


def fig_variance(w4):
    """CV-per-fold vs per-seed held-out macro-F1 for the two learned models."""
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    xs = {"random_forest": 1, "xgboost": 2}
    for m, label, c in (("random_forest", "Random Forest", "#5e81ac"),
                        ("xgboost", "XGBoost", "#a3be8c")):
        cv = w4["models"][m]["cv_macro_f1_per_fold"]
        seeds = w4["models"][m]["holdout_variance"]["macro_f1_per_seed"]
        x = xs[m]
        ax.scatter([x - 0.12] * len(cv), cv, s=22, color=c, marker="o",
                   label=f"{label} CV folds")
        ax.scatter([x + 0.12] * len(seeds), seeds, s=22, color=c, marker="x",
                   label=f"{label} test seeds")
        ax.plot([x - 0.22, x - 0.02], [np.mean(cv)] * 2, color=c, lw=2)
        ax.plot([x + 0.02, x + 0.22], [np.mean(seeds)] * 2, color=c, lw=2)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Random Forest", "XGBoost"])
    ax.set_ylabel("macro-F1")
    ax.set_title("Train CV (o) vs held-out per-seed (x)", fontsize=8)
    ax.set_ylim(0.78, 0.93)
    fig.savefig(FIG / "variance.png")
    plt.close(fig)


def _confusion(ax, matrix, title):
    m = np.array(matrix, dtype=float)
    im = ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(ACTIONS, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(ACTIONS, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("reference")
    ax.set_title(title, fontsize=8)
    thresh = m.max() / 2 if m.max() else 0.5
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(m[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if m[i, j] > thresh else "black")
    return im


def fig_confusion(w4, w5):
    """Confusion matrices: RF, XGBoost, Laya zero-shot, Laya fine-tuned."""
    rf = w4["models"]["random_forest"]["confusion"]["matrix"]
    xgb = w4["models"]["xgboost"]["confusion"]["matrix"]
    lz = w5["methods"]["laya_zeroshot"]["confusion"]["matrix"]
    lf = w5["methods"]["laya_finetuned"]["confusion"]["matrix"]
    fig, axs = plt.subplots(1, 4, figsize=(9.6, 2.7))
    _confusion(axs[0], rf, "Random Forest")
    _confusion(axs[1], xgb, "XGBoost")
    _confusion(axs[2], lz, "Laya zero-shot")
    _confusion(axs[3], lf, "Laya fine-tuned")
    fig.tight_layout()
    fig.savefig(FIG / "confusion.png")
    plt.close(fig)


def fig_laya_improvement(w5):
    """Laya zero-shot vs fine-tuned: macro-F1, ECE, and per-action F1."""
    z = w5["methods"]["laya_zeroshot"]
    f = w5["methods"]["laya_finetuned"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))

    # left: headline macro-F1 + ECE
    metrics = ["macro-F1", "ECE"]
    zvals = [z["macro_f1"], z["ece"]]
    fvals = [f["macro_f1"], f["ece"]]
    x = np.arange(len(metrics)); w = 0.35
    a1.bar(x - w / 2, zvals, w, label="zero-shot", color="#b48ead")
    a1.bar(x + w / 2, fvals, w, label="fine-tuned", color="#5e81ac")
    for i, (zv, fv) in enumerate(zip(zvals, fvals)):
        a1.text(i - w / 2, zv + 0.008, f"{zv:.3f}", ha="center", fontsize=7)
        a1.text(i + w / 2, fv + 0.008, f"{fv:.3f}", ha="center", fontsize=7)
    a1.set_xticks(x); a1.set_xticklabels(metrics)
    a1.set_title("Headline (macro-F1 up, ECE down)", fontsize=8)
    a1.legend(fontsize=7)

    # right: per-action F1
    za = {p["action"]: p["f1"] for p in z["per_action"]}
    fa = {p["action"]: p["f1"] for p in f["per_action"]}
    x = np.arange(len(ACTIONS))
    a2.bar(x - w / 2, [za[a] for a in ACTIONS], w, label="zero-shot", color="#b48ead")
    a2.bar(x + w / 2, [fa[a] for a in ACTIONS], w, label="fine-tuned", color="#5e81ac")
    a2.set_xticks(x); a2.set_xticklabels(ACTIONS, rotation=45, ha="right", fontsize=7)
    a2.set_ylabel("per-action F1"); a2.set_title("Collapse broken by fine-tune", fontsize=8)
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "laya_improvement.png")
    plt.close(fig)


def fig_netcost(w6):
    """Net cost per method + stacked raw-component contributions."""
    order = ["no_index", "rule_based", "random_forest", "xgboost"]
    labels = ["No-Index", "Rule-Based", "Random\nForest", "XGBoost"]
    m = w6["methods"]
    net = [m[k]["net_cost"] for k in order]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    colors = ["#999999", "#d08770", "#5e81ac", "#a3be8c"]
    a1.bar(labels, net, color=colors)
    a1.axhline(m["rule_based"]["net_cost"], ls="--", lw=0.8, color="#d08770")
    for i, v in enumerate(net):
        a1.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=7)
    a1.set_ylabel("net cost (lower is better)")
    a1.set_title("Net cost on held-out mix", fontsize=8)
    a1.set_ylim(0, max(net) * 1.15)

    # raw totals, normalized per-component to the max so all 4 fit one axis
    comps = ["read_runtime", "write_overhead", "index_storage_bytes", "index_build_time"]
    cnames = ["read", "write", "storage", "build"]
    raw = {k: m[k]["raw_components_total"] for k in order}
    maxc = {c: max(raw[k][c] for k in order) or 1.0 for c in comps}
    xw = 0.2
    xbase = np.arange(len(order))
    for j, (c, cn) in enumerate(zip(comps, cnames)):
        vals = [raw[k][c] / maxc[c] for k in order]
        a2.bar(xbase + (j - 1.5) * xw, vals, xw, label=cn)
    a2.set_xticks(xbase); a2.set_xticklabels(labels, fontsize=7)
    a2.set_ylabel("component (fraction of max)")
    a2.set_title("Raw-component trade-off", fontsize=8)
    a2.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "netcost.png")
    plt.close(fig)


def fig_two_dimensions(w4, w6):
    """Scatter: accuracy (x) vs net cost (y). Best = lower-right region."""
    methods = [("no_index", "No-Index", "#999999"),
               ("rule_based", "Rule-Based", "#d08770"),
               ("random_forest", "Random Forest", "#5e81ac"),
               ("xgboost", "XGBoost", "#a3be8c")]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    # Offsets to keep near-coincident RF/XGBoost labels from overlapping.
    label_off = {"no_index": (6, 4), "rule_based": (6, 4),
                 "random_forest": (6, 8), "xgboost": (6, -12)}
    for key, label, c in methods:
        f1 = (w4["baselines"][key]["macro_f1"] if key in w4["baselines"]
              else w4["models"][key]["holdout_variance"]["macro_f1_mean"])
        net = w6["methods"][key]["net_cost"]
        ax.scatter(f1, net, s=70, color=c, zorder=3)
        ax.annotate(label, (f1, net), textcoords="offset points",
                    xytext=label_off[key], fontsize=7)
    ax.set_xlabel("macro-F1 (higher better) ->")
    ax.set_ylabel("net cost (lower better)")
    ax.invert_yaxis()
    ax.set_title("Both dimensions (best = upper-right)", fontsize=8)
    ax.grid(True, ls=":", lw=0.5)
    fig.savefig(FIG / "two_dimensions.png")
    plt.close(fig)


def main():
    w4 = _load("week4-results.json")
    w5 = _load("week5-results.json")
    w6 = _load("week6-results.json")
    fig_accuracy_bar(w4)
    fig_variance(w4)
    fig_confusion(w4, w5)
    fig_laya_improvement(w5)
    fig_netcost(w6)
    fig_two_dimensions(w4, w6)
    print("wrote figures to", FIG)
    for p in sorted(FIG.glob("*.png")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
