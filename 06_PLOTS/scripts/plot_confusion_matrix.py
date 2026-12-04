import os
import argparse
import importlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# model set -> module holding its MODELS / DATASETS / load_preds
MODEL_SETS = {"M1-2": "plot_model_metrics", "M1": "plot_model_metrics_M1", "ALL": "plot_model_metrics_ALL"}
BASE = "/data1/morrisq/chhabrs1/"

#----
# Confusion matrices (Pred1 vs Cancer_Type) for every model on every ACCESS test set,
# for all samples and for high-confidence (Conf1 >= threshold) samples.
# Classes are the union of true and predicted labels, ordered by diagonal count (descending);
# the diagonal is outlined in red.
# --ap reads the adaptive-prior predictions written by plot_adaptive_prior.py instead.
# Outputs (out_dir/):
#   CM_<model_dir>_<dataset>_all.png / _highconf.png
#   CM_<model_dir>_<dataset>_all.csv / _highconf.csv
#--------


def confusion(df):
    classes = sorted(set(df["Cancer_Type"].astype(str)) | set(df["Pred1"].astype(str)))
    cm = pd.crosstab(df["Pred1"].astype(str), df["Cancer_Type"].astype(str),
                     rownames=["Predicted"], colnames=["True"])
    cm = cm.reindex(index=classes, columns=classes, fill_value=0)
    # sort classes by correct predictions (diagonal), largest first
    order = [c for _, c in sorted(zip(np.diag(cm), classes), reverse=True)]
    return cm.reindex(index=order, columns=order)


def plot_cm(cm, title, out_png, pdf=True):
    # fixed cell size (inches) so numbers stay legible however many classes there are
    n_cls = len(cm)
    cell = 0.62
    size = max(8, cell * n_cls + 4)
    fig, ax = plt.subplots(figsize=(size + 2, size))
    vals = cm.values
    im = ax.imshow(vals, cmap="Blues", aspect="equal")

    # light grid between cells
    ax.set_xticks(np.arange(n_cls + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_cls + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="lightgray", linewidth=0.5)
    ax.tick_params(which="minor", length=0)

    thresh = vals.max() / 2 if vals.max() > 0 else 1
    for i in range(n_cls):
        for j in range(n_cls):
            v = vals[i, j]
            ax.text(j, i, f"{v:d}", ha="center", va="center", fontsize=11,
                    fontweight="bold" if v > 0 else "normal",
                    color="white" if v > thresh else ("#222222" if v > 0 else "#c8c8c8"))

    # highlight correct predictions
    for i in range(n_cls):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="red", lw=1.5, linestyle="--"))

    # x: true samples per class (column sums); y: predictions per class (row sums)
    names = [c.replace(".", " ") for c in cm.index]
    ax.set_xticks(range(n_cls))
    ax.set_xticklabels([f"{c} (n={t:,})" for c, t in zip(names, vals.sum(axis=0))],
                       rotation=45, ha="right", fontsize=13)
    ax.set_yticks(range(n_cls))
    ax.set_yticklabels([f"{c} (n={t:,})" for c, t in zip(names, vals.sum(axis=1))], fontsize=13)
    ax.set_xlabel("True Class (n = true samples)", fontsize=16)
    ax.set_ylabel("Predicted Class (n = predictions)", fontsize=16)
    ax.set_title(title, fontsize=20, fontweight="bold", pad=20)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Number of Predictions", fontsize=14)
    cb.ax.tick_params(labelsize=12)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    # vector copy: stays sharp at any zoom
    if pdf:
        fig.savefig(out_png.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_png}" + (" (+ .pdf)" if pdf else ""))


def load_ap(ap_dir, model_dir, dataset):
    path = os.path.join(ap_dir, f"{model_dir}_{dataset}_AP.csv")
    if not os.path.exists(path):
        print(f"  [skip] missing: {path}")
        return None
    return pd.read_csv(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot confusion matrices for each model on the ACCESS test sets")
    parser.add_argument("-o", "--out_dir", default=os.path.join(BASE, "PLOTS", "output", "confusion_matrix"))
    parser.add_argument("-m", "--models", choices=list(MODEL_SETS), default="M1-4",
                        help="Model set: M1-4 (plot_model_metrics) or M1 XS/DETECT/SELECT (plot_model_metrics_M1)")
    parser.add_argument("-c", "--conf", type=float, default=0.75, help="High-confidence Conf1 threshold")
    parser.add_argument("--ap", action="store_true", help="Use adaptive-prior predictions from --ap_dir")
    parser.add_argument("--ap_dir", default=os.path.join(BASE, "PLOTS", "output", "adaptive_prior"),
                        help="Directory with <model_dir>_<dataset>_AP.csv (plot_adaptive_prior.py output)")
    parser.add_argument("--png_only", action="store_true", help="Write only the PNG (no .pdf / .csv)")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    mod = importlib.import_module(MODEL_SETS[args.models])
    MODELS, DATASETS, load_preds = mod.MODELS, mod.DATASETS, mod.load_preds
    tag_ap = "_AP" if args.ap else ""

    for dataset, fname in DATASETS.items():
        print(f"\n=== {dataset} ===")
        for model, model_dir in MODELS.items():
            df = load_ap(args.ap_dir, model_dir, dataset) if args.ap else load_preds(model_dir, fname)
            if df is None:
                continue
            df = df[df["Cancer_Type"].notna() & df["Pred1"].notna()]
            ap_txt = " + adaptive prior" if args.ap else ""
            for subset, sub in [("all", df), ("highconf", df[df["Conf1"] >= args.conf])]:
                if sub.empty:
                    continue
                cm = confusion(sub)
                acc = np.trace(cm.values) / cm.values.sum()
                subset_txt = "" if subset == "all" else f", Conf1 ≥ {args.conf} ({len(sub) / len(df):.0%} of samples)"
                title = f"{model}{ap_txt} on {dataset}{subset_txt}\n(n={len(sub):,}, accuracy={acc:.3f})"
                base = os.path.join(args.out_dir, f"CM_{model_dir}_{dataset}{tag_ap}_{subset}")
                if not args.png_only:
                    cm.to_csv(base + ".csv")
                plot_cm(cm, title, base + ".png", pdf=not args.png_only)
