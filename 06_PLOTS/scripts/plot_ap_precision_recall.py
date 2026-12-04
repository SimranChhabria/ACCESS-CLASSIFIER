"""Per-cancer-type precision and recall before vs after the adaptive prior (AP).

For each ACCESS test set: recompute the AP from the model's original predictions and the
prior file (same maths as plot_adaptive_prior.apply_prior), then draw one scatter per metric:
x = before AP, y = after AP, one dot per cancer type (size ~ n true samples),
blue = improved, red = declined, grey = unchanged; dashed line = no change.

Outputs (out_dir):
  AP_precision_recall_scatter_<dataset>.png
  AP_precision_recall_by_cancer_<dataset>.csv
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from plot_model_metrics_M1 import BASE, MODELS, DATASETS, load_preds
from plot_adaptive_prior import apply_prior, PRIOR_COL

PRIOR_FILE = os.path.join(BASE, "04_analysis", "output", "cancer_type_prior_36.csv")
OUT_DIR = os.path.join(BASE, "04_analysis", "PLOTS", "output", "adaptive_prior")
COLORS = {"improved": "#257de0", "declined": "#d03b3b", "unchanged": "#9c9c9c"}
TOL = 1e-9
N_LABEL_TOP = 6          # always label the N largest cancer types


def per_type(adj):
    types = sorted(adj["Cancer_Type"].unique())
    rows = {}
    for stage, col in [("Before", "orig_pred"), ("After", "Pred1")]:
        p, r, f, n = precision_recall_fscore_support(adj["Cancer_Type"], adj[col], labels=types, zero_division=0)
        npred = adj[col].value_counts().reindex(types).fillna(0).astype(int).values
        rows.update({f"Precision_{stage}": p, f"Recall_{stage}": r, f"F1_{stage}": f, f"n_pred_{stage}": npred})
    out = pd.DataFrame(rows, index=types)
    out.insert(0, "n", n)
    for m in ("Precision", "Recall", "F1"):
        out[f"{m}_Change"] = out[f"{m}_After"] - out[f"{m}_Before"]
    return out.rename_axis("Cancer_Type")


def status(delta):
    return np.where(delta > TOL, "improved", np.where(delta < -TOL, "declined", "unchanged"))


def scatter(ax, d, metric, title):
    b, a, n = d[f"{metric}_Before"], d[f"{metric}_After"], d["n"]
    st = status(a - b)
    w_b, w_a = np.average(b, weights=n), np.average(a, weights=n)
    sizes = 40 + 460 * np.sqrt(n / n.max())
    lo, hi = -0.05, 1.05
    ax.plot([lo, hi], [lo, hi], ls="--", color="#aaaaaa", lw=1.2, zorder=1)
    for s in ("unchanged", "improved", "declined"):
        m = st == s
        ax.scatter(b[m], a[m], s=sizes[m], color=COLORS[s], edgecolor="#333333", linewidth=0.6, zorder=3,
                   alpha=0.9, label=f"{s} ({m.sum()})")

    # label: largest types + every type that moved by >= 0.15; greedy placement around the dot
    big = set(n.nlargest(N_LABEL_TOP).index)
    lab = d[(np.abs(a - b) >= 0.15) | d.index.isin(big)].copy()
    lab = lab.loc[n[lab.index].sort_values(ascending=False).index]
    boxes = [(x - 0.012, y - 0.012, x + 0.012, y + 0.012) for x, y in zip(b, a)]   # keep off the dots
    offsets = [(0.03, 0.035), (-0.03, 0.035), (0.03, -0.035), (-0.03, -0.035), (0.04, 0), (-0.04, 0),
               (0, 0.07), (0, -0.07), (0.06, 0.08), (-0.06, 0.08), (0.06, -0.08), (-0.06, -0.08),
               (0, 0.11), (0, -0.11), (0.08, 0.13), (-0.08, 0.13), (0.08, -0.13), (-0.08, -0.13)]
    for ct in lab.index:
        x, y = b[ct], a[ct]
        txt = f"{ct.replace('.', ' ')} (n={int(n[ct])})"
        w, h = 0.0098 * len(txt), 0.028
        for dx, dy in offsets:
            ha = "left" if dx >= 0 else "right"
            tx, ty = x + dx, y + dy
            x0 = tx if ha == "left" else tx - w
            bx = (x0, ty - h / 2, x0 + w, ty + h / 2)
            inside = -0.04 <= bx[0] and bx[2] <= 1.06 and -0.04 <= bx[1] and bx[3] <= 1.06
            clash = any(not (bx[2] < o[0] or bx[0] > o[2] or bx[3] < o[1] or bx[1] > o[3]) for o in boxes)
            if inside and not clash:
                break
        boxes.append(bx)
        ax.annotate(txt, (x, y), (tx, ty), fontsize=7.5, ha=ha, va="center", color="#191919",
                    fontweight="bold", zorder=4,
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, shrinkA=0, shrinkB=4))

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"{metric} before adaptive prior", fontsize=11)
    ax.set_ylabel(f"{metric} after adaptive prior", fontsize=11)
    ax.set_title(f"{metric} change by cancer type\n{title}", fontsize=12, fontweight="bold", pad=22)
    ax.text(0.5, 1.012, f"weighted {metric.lower()} {w_b:.3f} → {w_a:.3f} ({w_a - w_b:+.3f});  "
            f"improved {(st == 'improved').sum()}, unchanged {(st == 'unchanged').sum()}, "
            f"declined {(st == 'declined').sum()}", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.5, color="#444444")
    ax.grid(color="#eeeeee", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=8, markerscale=0.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-p", "--prior", default=PRIOR_FILE)
    p.add_argument("-o", "--out_dir", default=OUT_DIR)
    p.add_argument("-m", "--models", choices=["M1", "ALL"], default="M1",
                   help="M1: M1-IMPACT-ACCESS-1-XS; ALL: M1-IMPACT-ACCESS-ALL-XS (plot_model_metrics_ALL)")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    global MODELS, DATASETS, load_preds
    if a.models == "ALL":
        import plot_model_metrics_ALL as cfg
        MODELS, DATASETS, load_preds = cfg.MODELS, cfg.DATASETS, cfg.load_preds
    prior = pd.read_csv(a.prior).set_index("Cancer_Type")[PRIOR_COL]

    for model, model_dir in MODELS.items():
        for dataset, fname in DATASETS.items():
            df = load_preds(model_dir, fname)
            if df is None:
                continue
            adj = apply_prior(df, prior)
            d = per_type(adj)
            d.round(4).to_csv(f"{a.out_dir}/AP_precision_recall_by_cancer_{dataset}.csv")
            acc_b = (adj.orig_pred == adj.Cancer_Type).mean()
            acc_a = (adj.Pred1 == adj.Cancer_Type).mean()
            print(f"\n=== {model} | {dataset}: n={len(adj)}, {len(d)} cancer types, "
                  f"accuracy {acc_b:.3f} -> {acc_a:.3f}")
            print(d[["n", "n_pred_Before", "n_pred_After", "Precision_Before", "Precision_After",
                     "Recall_Before", "Recall_After"]].sort_values("n", ascending=False).round(3).to_string())

            fig, axes = plt.subplots(1, 2, figsize=(17, 8.5))
            title = f"{model}, Test ({dataset})"
            scatter(axes[0], d, "Precision", title)
            scatter(axes[1], d, "Recall", title)
            fig.tight_layout()
            out = f"{a.out_dir}/AP_precision_recall_scatter_{dataset}.png"
            fig.savefig(out, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"saved: {out}")


if __name__ == "__main__":
    main()
