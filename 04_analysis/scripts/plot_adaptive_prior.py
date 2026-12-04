import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from plot_model_metrics_M1 import BASE, MODELS, DATASETS, PANEL_LABELS, METRIC_COLS, MODEL_COLORS, load_preds
#from plot_model_metrics import BASE, MODELS, DATASETS, PANEL_LABELS, METRIC_COLS, MODEL_COLORS, load_preds
#----
# Apply the ACCESS adaptive prior (adaptive_prior.ipynb) to every model's predictions
# on every ACCESS test set, then compare before vs after:
#   p_adj(type) = p(type) * prior_access_over_impact(type), renormalised per sample
#   Pred1-3 / Conf1-3 recomputed from the adjusted probabilities
# Outputs (out_dir/adaptive_prior/):
#   <model>_<dataset>_AP.csv                 adjusted predictions (orig_pred / orig_prob kept)
#   AP_metrics_<dataset>_all.png / _highconf.png
#   AP_transitions_<dataset>.png             correct/incorrect changes per model
#   AP_f1_change_by_cancer_<dataset>.png     per-cancer-type F1 change per model
#   AP_metrics_summary.csv, AP_per_cancer_summary.csv
#--------

PRIOR_FILE = os.path.join(BASE, "PLOTS", "input", "cancer_type_prior_36.csv")
PRIOR_COL = "prior_access_over_impact"
STAGES = ["Before", "After"]


def metrics(true, pred):
    return {
        "Accuracy":  accuracy_score(true, pred),
        "Precision": precision_score(true, pred, average="macro", zero_division=0),
        "Recall":    recall_score(true, pred, average="macro", zero_division=0),
        "F1":        f1_score(true, pred, average="macro", zero_division=0),
    }


def apply_prior(df, prior):
    '''Multiply each cancer-type probability column by its prior and renormalise.
    Probability columns = columns named after a cancer type (prior, labels or predictions);
    a type with no prior keeps factor 1.'''
    names = set(prior.index) | set(df["Cancer_Type"].dropna()) | set(df["Pred1"].dropna())
    type_cols = [c for c in df.columns if c in names and pd.api.types.is_numeric_dtype(df[c])]
    no_prior = [c for c in type_cols if c not in prior.index]
    if no_prior:
        print(f"    [warn] no prior for {no_prior} - factor 1 used")
    factors = prior.reindex(type_cols).fillna(1.0).values

    out = df.copy()
    out["orig_pred"], out["orig_prob"] = out["Pred1"], out["Conf1"]
    probs = out[type_cols].values * factors
    probs = probs / probs.sum(axis=1, keepdims=True)
    out[type_cols] = probs
    order = np.argsort(-probs, axis=1)
    labels = np.array(type_cols, dtype=object)
    rows = np.arange(len(out))
    for k in range(3):
        out[f"Pred{k + 1}"] = labels[order[:, k]]
        out[f"Conf{k + 1}"] = probs[rows, order[:, k]]
    return out


def groups_of(df):
    return [("ALL", df)] + [(f"{code}\n({name})", df[df["Panel"] == code])
                            for code, name in PANEL_LABELS.items() if (df["Panel"] == code).any()]


def build_rows(adj, model, dataset, conf):
    rows = []
    for stage, pred, prob in [("Before", "orig_pred", "orig_prob"), ("After", "Pred1", "Conf1")]:
        for group, sub in groups_of(adj):
            high = sub[sub[prob] >= conf]
            for subset, s in [("all", sub), (f"Conf1>={conf}", high)]:
                if len(s) == 0:
                    continue
                rows.append({"Dataset": dataset, "Model": model, "Stage": stage, "Subset": subset,
                             "Group": group, "n": len(s), "Coverage": len(s) / len(sub),
                             "HighConfCorrect": (s["Cancer_Type"] == s[pred]).sum() / len(sub),
                             **metrics(s["Cancer_Type"], s[pred])})
    return rows


def per_cancer(adj, model, dataset):
    rows = []
    for ct in sorted(adj["Cancer_Type"].unique()):
        r = {"Dataset": dataset, "Model": model, "Cancer_Type": ct, "n": int((adj["Cancer_Type"] == ct).sum())}
        for stage, pred in [("Before", "orig_pred"), ("After", "Pred1")]:
            r[f"F1_{stage}"] = f1_score(adj["Cancer_Type"], adj[pred], labels=[ct], average=None, zero_division=0)[0]
            r[f"Recall_{stage}"] = recall_score(adj["Cancer_Type"], adj[pred], labels=[ct], average=None, zero_division=0)[0]
        r["F1_Change"] = r["F1_After"] - r["F1_Before"]
        rows.append(r)
    return rows


def style_axis(ax):
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def stage_legend(fig, models):
    handles = [Patch(color=MODEL_COLORS[list(MODELS).index(m)], label=m) for m in models]
    handles += [Patch(facecolor="white", edgecolor="#555555", hatch="///", label="Before prior"),
                Patch(facecolor="#555555", edgecolor="#555555", label="After prior")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.93))


def plot_before_after(res, dataset, subset, title, out_png):
    '''One panel per metric; per model a hatched (before) and solid (after) bar, for ALL samples.'''
    sub = res[(res["Subset"] == subset) & (res["Group"] == "ALL")]
    models = [m for m in MODELS if m in sub["Model"].unique()]
    fig, axes = plt.subplots(1, len(METRIC_COLS), figsize=(3.6 * len(METRIC_COLS), 4.6), sharey=True)
    w = 0.38
    for ax, metric in zip(axes, METRIC_COLS):
        for i, m in enumerate(models):
            col = MODEL_COLORS[list(MODELS).index(m)]
            for j, stage in enumerate(STAGES):
                v = sub[(sub["Model"] == m) & (sub["Stage"] == stage)][metric]
                if v.empty:
                    continue
                x = i + (j - 0.5) * w
                kw = dict(facecolor="white", edgecolor=col, hatch="///", linewidth=1.2) if stage == "Before" \
                    else dict(color=col)
                ax.bar(x, v.iloc[0], w * 0.92, **kw)
                ax.text(x, v.iloc[0] + 0.01, f"{v.iloc[0]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#333333")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=8)
        ax.set_title(metric if metric == "Accuracy" else f"{metric} (macro)", fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
        style_axis(ax)
    axes[0].set_ylabel("Score", fontsize=11)
    stage_legend(fig, models)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_png}")


def plot_highconf(res, dataset, conf, out_png):
    '''Coverage (Conf1 >= conf), accuracy on those samples and high-confidence correct
    (% of all samples), before vs after, per model.'''
    sub = res[(res["Subset"] != "all") & (res["Group"] == "ALL")]
    models = [m for m in MODELS if m in sub["Model"].unique()]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    w = 0.38
    for ax, (colname, ax_title, fmt) in zip(axes, [("Coverage", f"Samples with Conf1 ≥ {conf}", "{:.0%}"),
                                                   ("Accuracy", "Accuracy on those samples", "{:.2f}"),
                                                   ("HighConfCorrect", "High-confidence correct (% of all)", "{:.1%}")]):
        for i, m in enumerate(models):
            col = MODEL_COLORS[list(MODELS).index(m)]
            for j, stage in enumerate(STAGES):
                v = sub[(sub["Model"] == m) & (sub["Stage"] == stage)][colname]
                if v.empty:
                    continue
                x = i + (j - 0.5) * w
                kw = dict(facecolor="white", edgecolor=col, hatch="///", linewidth=1.2) if stage == "Before" \
                    else dict(color=col)
                ax.bar(x, v.iloc[0], w * 0.92, **kw)
                ax.text(x, v.iloc[0] + 0.01, fmt.format(v.iloc[0]), ha="center", va="bottom", fontsize=7, color="#333333")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=8)
        ax.set_title(ax_title, fontsize=11)
        ax.set_ylim(0, 1.08)
        style_axis(ax)
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    axes[2].yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    stage_legend(fig, models)
    fig.suptitle(f"{dataset}: high confidence before vs after adaptive prior", fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_png}")


def plot_transitions(trans, dataset, out_png):
    '''Per model: samples that stayed correct, were fixed, were broken, or stayed wrong.'''
    cats = [("Fixed (wrong → correct)", "#1baf7a"), ("Broken (correct → wrong)", "#d03b3b"),
            ("Stayed correct", "#b9d6f2"), ("Stayed wrong", "#d9d9d9")]
    t = trans[trans["Dataset"] == dataset].set_index("Model").reindex([m for m in MODELS if m in trans["Model"].unique()])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    left = np.zeros(len(t))
    for cat, col in cats:
        vals = t[cat].values / t["n"].values
        ax.barh(range(len(t)), vals, left=left, color=col, edgecolor="white", label=cat)
        for k, (v, c) in enumerate(zip(vals, t[cat].values)):
            if v > 0.04:
                ax.text(left[k] + v / 2, k, f"{c}", ha="center", va="center", fontsize=8, color="#222222")
        left += vals
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{m}  (net {t.loc[m, 'Fixed (wrong → correct)'] - t.loc[m, 'Broken (correct → wrong)']:+d})"
                        for m in t.index], fontsize=9)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlim(0, 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8.5)
    ax.set_title(f"{dataset}: how the adaptive prior changed each prediction", fontsize=12, fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_png}")


def plot_f1_change(pc, dataset, out_png):
    '''Heatmap: per-cancer-type F1 change (after - before) for each model.'''
    d = pc[pc["Dataset"] == dataset]
    models = [m for m in MODELS if m in d["Model"].unique()]
    mat = d.pivot_table(index="Cancer_Type", columns="Model", values="F1_Change").reindex(columns=models)
    n = d.groupby("Cancer_Type")["n"].first()
    mat = mat.loc[n.sort_values(ascending=False).index]
    lim = max(0.05, np.nanmax(np.abs(mat.values)))
    fig, ax = plt.subplots(figsize=(1.4 * len(models) + 4, 0.28 * len(mat) + 1.6))
    im = ax.imshow(mat.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if pd.notna(v) and abs(v) >= 0.005:
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) > 0.6 * lim else "#222222")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=8)
    ax.set_yticks(range(len(mat)))
    ax.set_yticklabels([f"{c.replace('.', ' ')} (n={n[c]})" for c in mat.index], fontsize=7.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("F1 after − before", fontsize=9)
    ax.set_title(f"{dataset}: per-cancer-type F1 change from the adaptive prior", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply the ACCESS adaptive prior to M1-M4 and plot before vs after")
    parser.add_argument("-o", "--out_dir", default=os.path.join(BASE, "PLOTS", "output", "adaptive_prior"))
    parser.add_argument("-p", "--prior", default=PRIOR_FILE)
    parser.add_argument("-c", "--conf", type=float, default=0.75)
    parser.add_argument("-m", "--models", choices=["M1", "ALL"], default="M1",
                        help="M1: M1-IMPACT-ACCESS-1-XS; ALL: M1-IMPACT-ACCESS-ALL-XS (plot_model_metrics_ALL)")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.models == "ALL":
        import plot_model_metrics_ALL as cfg
        MODELS, DATASETS, load_preds = cfg.MODELS, cfg.DATASETS, cfg.load_preds

    prior = pd.read_csv(args.prior).set_index("Cancer_Type")[PRIOR_COL]
    all_rows, pc_rows, trans_rows = [], [], []
    for dataset, fname in DATASETS.items():
        print(f"\n=== {dataset} ===")
        for model, model_dir in MODELS.items():
            df = load_preds(model_dir, fname)
            if df is None:
                continue
            print(f"  {model}: {len(df)} samples")
            adj = apply_prior(df, prior)
            adj.to_csv(os.path.join(args.out_dir, f"{model_dir}_{dataset}_AP.csv"), index=False)
            all_rows += build_rows(adj, model, dataset, args.conf)
            pc_rows += per_cancer(adj, model, dataset)
            b, a = adj["orig_pred"] == adj["Cancer_Type"], adj["Pred1"] == adj["Cancer_Type"]
            trans_rows.append({"Dataset": dataset, "Model": model, "n": len(adj),
                               "Stayed correct": int((b & a).sum()), "Fixed (wrong → correct)": int((~b & a).sum()),
                               "Broken (correct → wrong)": int((b & ~a).sum()), "Stayed wrong": int((~b & ~a).sum())})

    res = pd.DataFrame(all_rows)
    pc = pd.DataFrame(pc_rows)
    trans = pd.DataFrame(trans_rows)
    for dataset in res["Dataset"].unique():
        r = res[res["Dataset"] == dataset]
        plot_before_after(r, dataset, "all", f"{dataset}: all samples, before vs after adaptive prior",
                          os.path.join(args.out_dir, f"AP_metrics_{dataset}_all.png"))
        plot_before_after(r, dataset, f"Conf1>={args.conf}",
                          f"{dataset}: high-confidence samples (Conf1 ≥ {args.conf}), before vs after adaptive prior",
                          os.path.join(args.out_dir, f"AP_metrics_{dataset}_highconf.png"))
        plot_highconf(r, dataset, args.conf, os.path.join(args.out_dir, f"AP_highconf_coverage_accuracy_{dataset}.png"))
        plot_transitions(trans, dataset, os.path.join(args.out_dir, f"AP_transitions_{dataset}.png"))
        plot_f1_change(pc, dataset, os.path.join(args.out_dir, f"AP_f1_change_by_cancer_{dataset}.png"))

    summary = res.copy()
    summary["Group"] = summary["Group"].str.replace("\n", " ")
    summary.round(4).to_csv(os.path.join(args.out_dir, "AP_metrics_summary.csv"), index=False)
    pc.round(4).to_csv(os.path.join(args.out_dir, "AP_per_cancer_summary.csv"), index=False)
    trans.to_csv(os.path.join(args.out_dir, "AP_transitions.csv"), index=False)

    print("\n=== ALL samples: before -> after ===")
    piv = summary[(summary["Group"] == "ALL")].pivot_table(index=["Dataset", "Model", "Subset"], columns="Stage",
                                                           values=["Accuracy", "F1", "Coverage"], sort=False)
    print(piv.round(3).to_string())
    print(f"\n=== High-confidence correct (% of all samples, Conf1 >= {args.conf}): before -> after ===")
    hc = summary[(summary["Group"] == "ALL") & (summary["Subset"] != "all")].pivot_table(
        index=["Dataset", "Model"], columns="Stage", values="HighConfCorrect", sort=False)[STAGES] * 100
    hc["Change (pt)"] = hc["After"] - hc["Before"]
    print(hc.round(2).to_string())
    print("\n" + trans.to_string(index=False))
    print(f"\nsaved outputs to {args.out_dir}")
