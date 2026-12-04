# plot_shap_per_cancer_type.py
# Top SHAP features per cancer type (high-confidence correct predictions), stacked by feature
# annotation. Same method and colours as GDD_ALL/06_SHAP_values/scripts/validation_SHAP_plots.ipynb:
#   effect = SHAP for continuous features; for binary features SHAP if present, -SHAP if absent
#   per type: mean effect over samples -> keep positive part -> normalise to proportions
#   -> sum per gene ("unit") -> top N genes, bars stacked by annotation.
#
# Usage:
#   python plot_shap_per_cancer_type.py --shap ../output/shap_values<LABEL>.csv \
#       --features /path/to/test_ft.csv --name ACCESS-PART2 [--conf 0.75 --n_top 15 --min_n 5]

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------- feature annotation
SBS_LABELS = {a + b + c + d for a in "ACGT" for b in "CT" for c in "ACGT" for d in "ACGT"}

CLINICAL = {"MSI_SCORE", "MSI_TYPE", "MSI_Score", "MSI_High", "Sex_F", "SEX", "ANCESTRY_LABEL",
            "YOST_INDEX_IMPUTED_MEDIAN", "CURRENT_AGE_DEID", "Sample_Primary"}
BURDEN = {"CVR_TMB_SCORE", "LogSNV_Mb", "LogINDEL_Mb", "CN_Burden", "FGA", "n_breakpoints"}
# non-biological; removed from the plots (as in the GDD_ALL notebook), except Sex_F which is kept
EXCLUDED = (CLINICAL | BURDEN) - {"Sex_F"}
# features where both values are informative (female/male): never sign-flipped when 0
NO_FLIP = {"Sex_F"}


def categorize_feature(col):
    """(annotation, category, unit) - identical rules to the GDD_ALL notebook."""
    if col == "Sex_F":
        return "Other (Clinical)", "Other", "Sex"
    if col == "TERTp":
        return "Promoter Mutation", "Mutation", "TERT"
    if "TRUNC" in col:
        return "Truncating Mutation", "Mutation", col.split("_")[0]
    if "ONCOGENIC" in col:
        return "Oncogenic Mutation", "Mutation", col.split("_")[0]
    if "hotspot" in col:
        return "Gene Specific Hotspot", "Hotspots", col.split("_")[0]
    if "." in col:
        return "Allele Specific Hotspot", "Hotspots", col.split(".")[0]
    if "fusion" in col:
        return "Intergenic Fusion", "Fusion", col.split("_")[0]
    if "Del_" in col or "Amp_" in col:
        return "Arm Level Copy Number", "CNA", col.split("_")[-1]
    if "SV" in col:
        return "Intragenic Fusion", "Fusion", col.split("_")[0]
    if "HomDel" in col or "Amp" in col:
        return "Focal Copy Number", "CNA", col.split("_")[0]
    if "Sig" in col:
        return "Signature Calculation", "Signature", col
    if col in SBS_LABELS:
        return "Substitution Count", "Signature", col
    if "_PATHWAY" in col:
        return "Other (Pathway)", "Other", col
    if col in CLINICAL:
        return "Other (Clinical)", "Other", col
    if col in BURDEN:
        return "Other (Mutation Burden)", "Other", col
    return "Any Mutation", "Mutation", col


CAT_COLORS = {
    "Gene Specific Hotspot": sns.color_palette("deep")[2],
    "Allele Specific Hotspot": sns.color_palette("pastel")[2],
    "Promoter Mutation": "xkcd:navy blue",
    "Oncogenic Mutation": "#134b87",
    "Truncating Mutation": sns.color_palette("deep")[0],
    "Any Mutation": sns.color_palette("pastel")[0],
    "Arm Level Copy Number": sns.color_palette("deep")[5],
    "Focal Copy Number": sns.color_palette("pastel")[5],
    "Signature Calculation": "#de7e5d",
    "Substitution Count": "#ffb18d",
    "Intragenic Fusion": "#fac205",
    "Intergenic Fusion": "#fff39a",
    "Other (Mutation Burden)": sns.color_palette("dark")[4],
    "Other (Clinical)": sns.color_palette("deep")[4],
    "Other (Pathway)": sns.color_palette("pastel")[4],
}
STACK_ORDER = list(CAT_COLORS)
CATEGORY_DISPLAY = {"Mutation": "Mutations", "CNA": "CNAs", "Hotspots": "Hotspots",
                    "Signature": "Signatures", "Fusion": "Fusions", "Other": "Other"}


# ---------------------------------------------------------------- effect + aggregation
def effect_matrix(sub, shap_cols, feat_names, binary_mask):
    """SHAP with sign flipped for absent binary features (effect of the feature being present)."""
    shap_v = sub[shap_cols].to_numpy()
    raw = sub[feat_names].to_numpy()
    sign = np.ones_like(shap_v)
    sign[:, binary_mask] = np.where(raw[:, binary_mask] != 0, 1, -1)
    return shap_v * sign


def positive_proportions(sub, shap_cols, feat_names, binary_mask, feat_info):
    mean_eff = pd.Series(effect_matrix(sub, shap_cols, feat_names, binary_mask).mean(axis=0),
                         index=shap_cols)
    pos = mean_eff.clip(lower=0)
    info = feat_info.copy()
    info["value"] = pos.values / (pos.sum() + 1e-12)
    return info


def draw_stacked_bars(ax, groups, info, group_col):
    for x, g in enumerate(groups):
        bottom = 0.0
        sub = info[info[group_col] == g]
        for ann in STACK_ORDER:
            v = sub.loc[sub["annotation"] == ann, "value"].sum()
            if v <= 0:
                continue
            ax.bar(x, v, bottom=bottom, width=0.7, color=CAT_COLORS[ann],
                   edgecolor="white", linewidth=0.6)
            bottom += v
    ax.set_xticks(range(len(groups)))
    ax.set_xlim(-0.6, len(groups) - 0.4)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Top SHAP features per cancer type")
    ap.add_argument("--shap", required=True, help="Wide SHAP CSV from pivot_shap_to_wide.py")
    ap.add_argument("--features", required=True, help="Test feature CSV (raw feature values)")
    ap.add_argument("--name", required=True, help="Dataset name for titles/filenames")
    ap.add_argument("--out_dir", default="../plots")
    ap.add_argument("--conf", type=float, default=0.75, help="Min Pred_Prob (after prior)")
    ap.add_argument("--n_top", type=int, default=15, help="Top genes per cancer type")
    ap.add_argument("--min_n", type=int, default=5, help="Min samples for a cancer-type panel")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    shap_df = pd.read_csv(args.shap)
    shap_cols = [c for c in shap_df.columns if c.endswith("_shap_value")
                 and c[:-len("_shap_value")] not in EXCLUDED]
    feat_names = [c[:-len("_shap_value")] for c in shap_cols]
    print(f"SHAP features retained: {len(shap_cols)} (excluded clinical/burden: "
          f"{sorted(set(c[:-11] for c in shap_df.columns if c.endswith('_shap_value')) & EXCLUDED)})")

    raw = pd.read_csv(args.features, usecols=["SAMPLE_ID"] + feat_names, low_memory=False)
    raw = raw.set_index("SAMPLE_ID")[feat_names].astype(float).fillna(0)
    raw.columns = feat_names                                       # avoid name clash on merge
    df = shap_df.set_index("SAMPLE_ID").join(raw, how="inner", rsuffix="")
    if len(df) != len(shap_df):
        raise ValueError(f"{len(shap_df) - len(df)} SHAP samples missing from --features")

    # binary = 0/1-valued across the whole dataset (not per subset)
    # (Sex_F excluded: male is as informative as female, so its SHAP is used as-is)
    binary_mask = (raw.isin([0, 1]).all() & ~raw.columns.isin(list(NO_FLIP))).to_numpy()

    feat_info = pd.DataFrame([categorize_feature(f) for f in feat_names],
                             columns=["annotation", "category", "unit"], index=shap_cols)

    hc = df[(df.Pred_Class == df.True_Cancer_Type) & (df.Pred_Prob >= args.conf)]
    counts = hc.True_Cancer_Type.value_counts()
    types = counts[counts >= args.min_n].index.tolist()
    skipped = counts[counts < args.min_n]
    print(f"High-confidence correct (Pred_Prob >= {args.conf}): {len(hc)} / {len(df)}")
    if len(skipped):
        print(f"Skipped (n < {args.min_n}): {skipped.to_dict()}")

    # ---- figure: one panel per cancer type + one 'all' panel by category
    n_panels = len(types) + 1
    ncols = 4
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 5.2 * nrows))
    axes = np.atleast_1d(axes).flatten()
    present = set()
    top_rows = []

    for ax, ct in zip(axes, types):
        info = positive_proportions(hc[hc.True_Cancer_Type == ct], shap_cols, feat_names,
                                    binary_mask, feat_info)
        gene_rank = info.groupby("unit")["value"].sum().sort_values(ascending=False)
        genes = gene_rank.head(args.n_top).index.tolist()
        sel = info[info["unit"].isin(genes)]
        present.update(sel.loc[sel.value > 0, "annotation"])
        draw_stacked_bars(ax, genes, sel, "unit")
        ax.set_xticklabels(genes, rotation=90, fontsize=9)
        ax.set_title(f"{ct.replace('.', ' ')}\n(n={counts[ct]})", fontsize=11, fontweight="bold")
        for rank, g in enumerate(genes, 1):
            s = sel[sel.unit == g]
            top_rows.append({"Cancer_Type": ct, "n": int(counts[ct]), "rank": rank, "unit": g,
                             "proportion": gene_rank[g],
                             "features": "; ".join(f"{i[:-11]}={v:.3f}" for i, v in
                                                   s.value[s.value > 0].sort_values(ascending=False).items())})

    agg_ax = axes[len(types)]
    info_all = positive_proportions(hc[hc.True_Cancer_Type.isin(types)], shap_cols, feat_names,
                                    binary_mask, feat_info)
    cats = info_all.groupby("category")["value"].sum().sort_values(ascending=False).index.tolist()
    present.update(info_all.loc[info_all.value > 0, "annotation"])
    draw_stacked_bars(agg_ax, cats, info_all, "category")
    agg_ax.set_xticklabels([CATEGORY_DISPLAY.get(c, c) for c in cats], rotation=90, fontsize=9)
    agg_ax.set_title(f"All plotted types\n(n={int(counts[types].sum())})", fontsize=11, fontweight="bold")

    for ax in axes[n_panels:]:
        ax.axis("off")
    for i, ax in enumerate(axes[:n_panels]):
        if i % ncols == 0:
            ax.set_ylabel("SHAP importance proportion", fontsize=10)
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        sns.despine(ax=ax)

    labels = [a for a in STACK_ORDER if a in present]
    handles = [plt.Rectangle((0, 0), 1, 1, color=CAT_COLORS[a]) for a in labels]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=10)
    fig.suptitle(f"{args.name}: top SHAP features per cancer type "
                 f"(correct, Pred_Prob ≥ {args.conf}, adaptive prior)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.98))

    stem = os.path.join(args.out_dir, f"{args.name}_SHAP_top_features_per_cancer_type")
    for ext in ("pdf", "png"):
        plt.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    pd.DataFrame(top_rows).to_csv(f"{stem}.csv", index=False)
    print(f"Saved {stem}.pdf/.png/.csv")
