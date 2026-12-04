import os
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

#----
# Compare M1-M4 on the ACCESS test sets (PART-2 and VALIDATION):
#   Accuracy + macro Precision / Recall / F1, per panel and ALL,
#   for all samples and for high-confidence (Conf1 >= threshold) samples.
# Reads the prediction CSVs written by each model's 03_analysis/scripts/run_test_samples.sh
#--------

BASE = "/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER"

MODELS = {
    "M1 (XS)":      "M1-IMPACT-ACCESS-1-XS"
}

DATASETS = {
    "ACCESS-PART-2":      "{m}-ACCESS-PART-2-OUT-PREDS.csv",
    "ACCESS-VALIDATION":  "{m}-ACCESS-PART-VALIDATION-OUT.csv",
}

PANEL_LABELS = {
    "XS1": "ACCESS129",
    "XS2": "ACCESS146",
    "IM3": "IMPACT341",
    "IM5": "IMPACT410",
    "IM6": "IMPACT468",
    "IM7": "IMPACT505",
}

METRIC_COLS  = ["Accuracy", "Precision", "Recall", "F1"]
# fixed model -> colour mapping (same colour for a model in every figure)
MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def metrics(true, pred):
    return {
        "Accuracy":  accuracy_score(true, pred),
        "Precision": precision_score(true, pred, average="macro",),
        "Recall":    recall_score(true, pred, average="macro"),
        "F1":        f1_score(true, pred, average="macro"),
    }


def load_preds(model_dir, fname):
    path = os.path.join(BASE, "04_analysis", "output", fname.format(m=model_dir))
    if not os.path.exists(path):
        print(f"  [skip] missing: {path}")
        return None
    df = pd.read_csv(path)
    df = df[df["Cancer_Type"].notna()].copy()
    df["Conf1"] = pd.to_numeric(df["Conf1"], errors="coerce")
    df["Panel"] = df["SAMPLE_ID"].str.extract(r"-(XS\d+|IM\d+)$", expand=False)
    return df


def build_rows(df, full_df, model, subset):
    # Coverage = fraction of the group's samples (in full_df) that are kept in df
    # HighConfCorrect = correct samples kept in df / all of the group's samples (= Coverage * Accuracy)
    rows = []
    groups = [("ALL", df, full_df)] + [(f"{code}\n({name})", df[df["Panel"] == code], full_df[full_df["Panel"] == code])
                                       for code, name in PANEL_LABELS.items()]
    for group, sub, full_sub in groups:
        if len(sub) == 0:
            continue
        rows.append({"Model": model, "Subset": subset, "Group": group, "n": len(sub),
                     "Coverage": len(sub) / len(full_sub),
                     "HighConfCorrect": (sub["Cancer_Type"] == sub["Pred1"]).sum() / len(full_sub),
                     **metrics(sub["Cancer_Type"], sub["Pred1"])})
    return rows


def plot_comparison(res, title, out_png):
    models = [m for m in MODELS if m in res["Model"].unique()]
    groups = list(dict.fromkeys(res["Group"]))  # keep order: ALL first, then panels
    width  = 0.8 / len(models)

    fig, axes = plt.subplots(1, len(METRIC_COLS), figsize=(4.2 * len(METRIC_COLS), 4.8), sharey=True)
    for ax, metric in zip(axes, METRIC_COLS):
        for i, model in enumerate(models):
            sub = res[res["Model"] == model].set_index("Group").reindex(groups)
            offsets = [g + (i - (len(models) - 1) / 2) * width for g in range(len(groups))]
            bars = ax.bar(offsets, sub[metric], width * 0.92, label=model,
                          color=MODEL_COLORS[list(MODELS).index(model)])
            for bar, val in zip(bars, sub[metric]):
                if pd.notna(val):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            f"{val:.2f}", ha="center", va="bottom", fontsize=6.5, color="#333333")

        # sample counts under each group (same test samples for every model)
        n_per_group = res[res["Model"] == models[0]].set_index("Group").reindex(groups)["n"]
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{g}\nn={int(n):,}" if pd.notna(n) else g
                            for g, n in zip(groups, n_per_group)], fontsize=8)
        ax.set_title(metric if metric == "Accuracy" else f"{metric} (macro)", fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Score", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_png}")


def plot_highconf(res, conf, title, out_png):
    '''
    Three panels: % of samples with Conf1 >= conf (coverage), accuracy on those samples,
    and % of all samples that are high-confidence AND correct, per model, for ALL and each panel.
    '''
    high   = res[res["Subset"] != "all"]
    models = [m for m in MODELS if m in high["Model"].unique()]
    groups = list(dict.fromkeys(res["Group"]))
    width  = 0.8 / len(models)
    panels = [("Coverage", f"High-confidence samples (Conf1 ≥ {conf})", "{:.0%}"),
              ("Accuracy", "Accuracy on high-confidence samples", "{:.2f}"),
              ("HighConfCorrect", f"High-confidence correct (% of all samples)", "{:.0%}")]

    fig, axes = plt.subplots(1, len(panels), figsize=(18, 4.8))
    for ax, (col, ax_title, fmt) in zip(axes, panels):
        for i, model in enumerate(models):
            sub = high[high["Model"] == model].set_index("Group").reindex(groups)
            offsets = [g + (i - (len(models) - 1) / 2) * width for g in range(len(groups))]
            bars = ax.bar(offsets, sub[col], width * 0.92, label=model,
                          color=MODEL_COLORS[list(MODELS).index(model)])
            for bar, val in zip(bars, sub[col]):
                if pd.notna(val):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            fmt.format(val), ha="center", va="bottom", fontsize=7, color="#333333")

        # total samples per group (before the confidence filter)
        n_per_group = res[(res["Model"] == models[0]) & (res["Subset"] == "all")].set_index("Group").reindex(groups)["n"]
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{g}\nn={int(n):,}" if pd.notna(n) else g
                            for g, n in zip(groups, n_per_group)], fontsize=8)
        ax.set_title(ax_title, fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    axes[1].yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    axes[2].yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot M1 metrics on ACCESS test sets")
    parser.add_argument("-o", "--out_dir", default=os.path.join(BASE, "PLOTS", "output"), help="Output directory")
    parser.add_argument("-c", "--conf", type=float, default=0.75, help="High-confidence Conf1 threshold")
    parser.add_argument("-m", "--models", choices=["M1", "ALL"], default="M1",
                        help="M1: M1-IMPACT-ACCESS-1-XS (this file); ALL: M1-IMPACT-ACCESS-ALL-XS (plot_model_metrics_ALL)")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.models == "ALL":
        import plot_model_metrics_ALL as cfg
        MODELS, DATASETS, load_preds = cfg.MODELS, cfg.DATASETS, cfg.load_preds

    all_rows = []
    for dataset, fname in DATASETS.items():
        print(f"\n=== {dataset} ===")
        rows = []
        for model, model_dir in MODELS.items():
            df = load_preds(model_dir, fname)
            if df is None:
                continue
            high = df[df["Conf1"] >= args.conf]
            rows += build_rows(df, df, model, "all")
            rows += build_rows(high, df, model, f"Conf1>={args.conf}")
        if not rows:
            continue

        res = pd.DataFrame(rows)
        res.insert(0, "Dataset", dataset)
        all_rows.append(res)

        for subset, sub in res.groupby("Subset", sort=False):
            print(f"\n-- {subset} --")
            print(sub.pivot_table(index="Group", columns="Model", values=METRIC_COLS, sort=False).round(4).to_string())
            if subset == "all":
                title, tag = f"{dataset}: model comparison", "all"
            else:
                print(f"\n-- high-confidence correct (% of all samples, Conf1 >= {args.conf}) --")
                print((sub.pivot_table(index="Group", columns="Model", values="HighConfCorrect", sort=False) * 100)
                      .round(2).to_string())
                cov = sub[sub["Group"] == "ALL"].set_index("Model")["Coverage"]
                cov_txt = ", ".join(f"{m.split()[0]} {c:.0%}" for m, c in cov.items())
                title = f"{dataset}: high confidence (Conf1 ≥ {args.conf}) — coverage {cov_txt}"
                tag = "highconf"
            plot_comparison(sub, title, os.path.join(args.out_dir, f"metrics_{dataset}_{tag}.png"))

        plot_highconf(res, args.conf, f"{dataset}: high-confidence coverage and accuracy",
                      os.path.join(args.out_dir, f"highconf_coverage_accuracy_{dataset}.png"))

    if all_rows:
        summary = pd.concat(all_rows, ignore_index=True)
        summary["Group"] = summary["Group"].str.replace("\n", " ")
        out_csv = os.path.join(args.out_dir, f"metrics_summary_{args.models}.csv")
        summary.round(4).to_csv(out_csv, index=False)
        print(f"\nsaved: {out_csv}")
