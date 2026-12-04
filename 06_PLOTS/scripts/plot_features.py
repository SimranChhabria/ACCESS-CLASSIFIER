"""Compare the feature sets extracted for MSK-ACCESS vs MSK-IMPACT.

Reads only the header of each extracted feature table, maps every column to its
feature category (annotation) and writes:
  - feature_counts_ACCESS_vs_IMPACT.png : feature count per category, IMPACT vs ACCESS
  - feature_overlap_ACCESS_vs_IMPACT.png: per category, features shared / IMPACT-only / ACCESS-only
  - feature_counts_ACCESS_vs_IMPACT.csv : the numbers behind both plots
  - feature_list_ACCESS_vs_IMPACT.csv   : every feature with its category and which panel(s) have it
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = "/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER"
DEFAULTS = {
    "impact_ft":  f"{BASE}/01_extract_features/output/impact_genomic_dedup_ft.csv",
    "access_ft":  f"{BASE}/01_extract_features/output/access_genomic_dedup_ft.csv",
    "impact_cat": "/data1/morrisq/chhabrs1/GDD-CLASSIFIER/extract_data/feature_categories_IMPACT.csv",
    "access_cat": f"{BASE}/01_extract_features/access_ft/feature_categories_ACCESS.csv",
    "out_dir":    f"{BASE}/04_analysis/PLOTS/output/features",
}

# Display order (top to bottom); categories absent from both panels are dropped
CATEGORY_ORDER = [
    "Allele Specific Hotspot", "Gene Specific Hotspot",
    "Any Mutation", "Truncating Mutation", "Oncogenic Mutation", "Promoter Mutation",
    "Focal Copy Number", "Arm Level Copy Number",
    "Substitution Count", "Signature Calculation",
    "Intergenic Fusion", "Intragenic Fusion",
    "Other (Pathway)", "Other (Mutation Burden)", "Other (Clinical)",
]
EXCLUDE = {"Metadata"}

COLORS = {"IMPACT": "#257de0", "ACCESS": "#f47230"}            # categorical slots 1, 2
OVERLAP_COLORS = {"Shared": "#9c9c9c", "IMPACT only": COLORS["IMPACT"], "ACCESS only": COLORS["ACCESS"]}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load_features(ft_path, cat_path):
    cols = pd.read_csv(ft_path, nrows=0).columns
    cat = pd.read_csv(cat_path).drop_duplicates("col_name").set_index("col_name")["annotation"]
    annot = cat.reindex(cols)
    unmapped = annot[annot.isna()].index.tolist()
    if unmapped:
        print(f"  {os.path.basename(ft_path)}: {len(unmapped)} columns without a category (skipped): {unmapped}")
    annot = annot.dropna()
    return annot[~annot.isin(EXCLUDE)]


def style(ax):
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_counts(counts, path):
    cats = counts.index
    x = np.arange(len(cats))
    w = 0.38
    fig, ax = plt.subplots(figsize=(0.8 * len(cats) + 3, 7))
    for i, panel in enumerate(["IMPACT", "ACCESS"]):
        vals = counts.loc[cats, panel].values
        off = (i - 0.5) * w                         # IMPACT left, ACCESS right
        ax.bar(x + off, np.where(vals > 0, vals, np.nan), width=w - 0.04,
               color=COLORS[panel], label=f"{panel} ({counts[panel].sum():,} features)")
        for xx, v in zip(x + off, vals):
            ax.text(xx, v * 1.08 if v > 0 else 1.05, f"{v:,}", ha="center", va="bottom",
                    fontsize=7.5, color=TEXT, rotation=90 if v >= 1000 else 0)
    ax.set_yscale("log")
    ax.set_ylim(0.9, counts[["IMPACT", "ACCESS"]].values.max() * 4)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=45, ha="right", color=TEXT)
    ax.set_ylabel("Number of features (log scale)", color=TEXT2)
    ax.set_title("Features per category: MSK-IMPACT vs MSK-ACCESS", color=TEXT, loc="left", fontsize=13)
    style(ax)
    ax.legend(frameon=False, loc="upper right", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved: {path}")


def plot_overlap(counts, path):
    cats = counts.index
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(0.8 * len(cats) + 3, 7))
    grps = list(OVERLAP_COLORS)
    raw = counts.loc[cats, grps].astype(int)
    pct = 100 * raw.div(raw.sum(axis=1), axis=0)            # 100%-stacked so small categories stay visible
    bottom = np.zeros(len(cats))
    for grp, col in OVERLAP_COLORS.items():
        vals = pct[grp].values
        ax.bar(x, vals, bottom=bottom, width=0.7, color=col, edgecolor="white", linewidth=1,
               label=f"{grp} ({raw[grp].sum():,})")
        for xx, b, v, n in zip(x, bottom, vals, raw[grp].values):
            if v >= 8:                                      # count inside the segment when it fits
                ax.text(xx, b + v / 2, f"{n:,}", ha="center", va="center", fontsize=7.5,
                        color="white" if grp != "Shared" else TEXT)
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={raw.loc[c].sum():,})" for c in cats], rotation=45, ha="right", color=TEXT)
    ax.set_ylabel("% of features in category (union of both panels)", color=TEXT2)
    ax.set_title("Feature overlap between MSK-IMPACT and MSK-ACCESS", color=TEXT, loc="left", fontsize=13, pad=28)
    style(ax)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k}", default=v)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    impact = load_features(a.impact_ft, a.impact_cat)
    access = load_features(a.access_ft, a.access_cat)

    # one row per feature; category taken from IMPACT, else ACCESS
    feats = pd.DataFrame({"IMPACT": impact, "ACCESS": access})
    feats["annotation"] = feats["IMPACT"].fillna(feats["ACCESS"])
    disagree = feats.dropna(subset=["IMPACT", "ACCESS"]).query("IMPACT != ACCESS")
    if len(disagree):
        print(f"  WARNING: {len(disagree)} shared features have different categories:\n{disagree.head(10)}")
    feats["in_IMPACT"] = feats["IMPACT"].notna()
    feats["in_ACCESS"] = feats["ACCESS"].notna()
    feats["group"] = np.select([feats.in_IMPACT & feats.in_ACCESS, feats.in_IMPACT],
                               ["Shared", "IMPACT only"], "ACCESS only")
    feats = feats[["annotation", "in_IMPACT", "in_ACCESS", "group"]].rename_axis("feature")
    feats.sort_values(["annotation", "group"]).to_csv(f"{a.out_dir}/feature_list_ACCESS_vs_IMPACT.csv")

    order = [c for c in CATEGORY_ORDER if c in set(feats.annotation)]
    order += sorted(set(feats.annotation) - set(order))     # any category not in the list goes last
    counts = pd.DataFrame({
        "IMPACT": feats[feats.in_IMPACT].annotation.value_counts(),
        "ACCESS": feats[feats.in_ACCESS].annotation.value_counts(),
    }).join(pd.crosstab(feats.annotation, feats.group)).reindex(order).fillna(0).astype(int)
    counts = counts.reindex(columns=["IMPACT", "ACCESS", "Shared", "IMPACT only", "ACCESS only"], fill_value=0)
    counts["ACCESS_%_of_IMPACT"] = (100 * counts.ACCESS / counts.IMPACT.replace(0, np.nan)).round(1)
    counts.loc["TOTAL"] = counts.drop(columns="ACCESS_%_of_IMPACT").sum()
    counts.loc["TOTAL", "ACCESS_%_of_IMPACT"] = round(100 * counts.loc["TOTAL", "ACCESS"] / counts.loc["TOTAL", "IMPACT"], 1)
    int_cols = ["IMPACT", "ACCESS", "Shared", "IMPACT only", "ACCESS only"]
    counts[int_cols] = counts[int_cols].astype(int)
    counts.rename_axis("annotation").to_csv(f"{a.out_dir}/feature_counts_ACCESS_vs_IMPACT.csv")
    print(counts.to_string())

    body = counts.drop(index="TOTAL")
    plot_counts(body, f"{a.out_dir}/feature_counts_ACCESS_vs_IMPACT.png")
    plot_overlap(body, f"{a.out_dir}/feature_overlap_ACCESS_vs_IMPACT.png")


if __name__ == "__main__":
    main()
