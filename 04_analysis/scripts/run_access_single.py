# run_access_single.py
# Run the ACCESS-CLASSIFIER ensemble (M1-IMPACT-ACCESS-1-XS) on a single sample and report
# the top-3 predictions (after the ACCESS adaptive prior), all class probabilities, and the
# top-10 SHAP features.
#   - ACCESS feature list, class order and model
#   - adaptive prior applied (same formula as plot_adaptive_prior.py); raw top call also reported
#   - SHAP explains the prior-adjusted probability of the prior-adjusted top class against the
#     ACCESS-only background (same setup as 05_SHAP_values/scripts/generate_SHAP_values.py)
#   - readable feature labels generated from ACCESS feature names
#
# Usage:
#   python run_access_single.py --input sample_features.csv --out result.csv [--sample_id P-...-XS1]
#   --input is a feature table (one row per sample, SAMPLE_ID column, model features as columns),
#   e.g. a row of 02_prep_data/output/access_genomic_part_2_ft.csv

import argparse
import sys

import joblib
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn.functional as F

BASE = "/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER"
sys.path.insert(0, f"{BASE}/03_train_data/scripts/")    # EnsembleClassifier / MLP for torch.load
from ensemble_xs import EnsembleClassifier  # noqa: F401,E402

DEFAULTS = {
    "ensemble":     f"{BASE}/03_train_data/output/ensemble_M1-IMPACT-ACCESS-1-XS.pt",
    "col_list":     f"{BASE}/05_SHAP_values/inputs/ft_colnames_M1-IMPACT-ACCESS-1-XS.csv",
    "labels_train": f"{BASE}/02_prep_data/output/labels_train_M1-IMPACT-ACCESS-1-XS.csv",
    "prior":        f"{BASE}/04_analysis/output/cancer_type_prior_36.csv",
    "background":   f"{BASE}/05_SHAP_values/output/kmeans_output_XS_PART1_k100.bz2",
}
HIGH_CONF = 0.75
SBS_LABELS = {a + b + c + d for a in "ACGT" for b in "CT" for c in "ACGT" for d in "ACGT"}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- prediction
def ensemble_probs(model, x, prior_w=None):
    """Ensemble-averaged class probabilities (n, n_classes); adaptive prior applied if prior_w given."""
    with torch.no_grad():
        logits_list = model(torch.from_numpy(np.asarray(x)).float().to(device))
        probs = torch.stack([F.softmax(l, dim=1) for l in logits_list], dim=2).mean(dim=2).cpu().numpy()
    if prior_w is not None:
        probs = probs * prior_w
        probs = probs / probs.sum(axis=1, keepdims=True)
    return probs


def top_k(probs, ctypes, k=3):
    order = np.argsort(probs)[::-1][:k]
    return [(ctypes[i], float(probs[i])) for i in order]


# ---------------------------------------------------------------- feature labels
def describe_feature(col, value):
    """Readable label for a feature and its value in this sample."""
    present = value != 0
    if col == "Sex_F":
        return "Sex: female" if present else "Sex: male"
    if col == "Sample_Primary":
        return "Primary tumour sample" if present else "Metastatic sample"
    if col in SBS_LABELS:
        return f"Substitution context {col} = {value:.3g}"
    if col.startswith("Sig_"):
        return f"Mutational signature {col[4:]} = {value:.3g}"
    if col.endswith("_PATHWAY"):
        what = f"{col[:-8].replace('_', ' ')} pathway alteration"
    elif col == "TERTp":
        what = "TERT promoter mutation"
    elif "TRUNC" in col:
        what = f"{col.split('_')[0]} truncating mutation"
    elif "ONCOGENIC" in col:
        what = f"{col.split('_')[0]} oncogenic mutation"
    elif "hotspot" in col:
        what = f"{col.split('_')[0]} hotspot mutation"
    elif "." in col:
        what = f"{col.split('.')[0]} {col.split('.', 1)[1]} mutation"
    elif "fusion" in col:
        what = f"{col.split('_')[0]} fusion"
    elif col.endswith("_SV"):
        what = f"{col.split('_')[0]} structural variant"
    elif "HomDel" in col:
        what = f"{col.split('_')[0]} homozygous deletion"
    elif "Amp" in col:
        what = f"{col.split('_')[0]} amplification"
    else:
        what = f"{col} mutation"
    if set(np.atleast_1d(value)) <= {0, 1}:
        return f"{what} present" if present else f"No {what}"
    return f"{what} = {value:.3g}"


# ---------------------------------------------------------------- SHAP
def top_shap_single(model, x, pred_ind, colnames, background, prior_w, nsamples, n_top=10):
    def spec_prob_function(z):
        return ensemble_probs(model, z, prior_w)[:, pred_ind]

    explainer = shap.KernelExplainer(spec_prob_function, background)
    sv = np.ravel(explainer.shap_values(x, nsamples=nsamples))
    df = pd.DataFrame({"Feature": colnames, "Feature_Value": np.ravel(x), "Shapley_Value": sv})
    df = df[df.Shapley_Value != 0].sort_values("Shapley_Value", ascending=False)
    df["Shapley_Column"] = [describe_feature(c, v) for c, v in zip(df.Feature, df.Feature_Value)]
    base = float(np.ravel(explainer.expected_value)[0])
    return df.head(n_top).reset_index(drop=True), base, float(sv.sum()), df.reset_index(drop=True)


# ---------------------------------------------------------------- per-patient plot
POS_COLOR, NEG_COLOR = "#d62728", "#4878d0"   # pushes toward / away from the predicted class
TITLE_COLOR = "#1f6fb2"
PANEL_LABELS = {"XS1": "ACCESS129", "XS2": "ACCESS146",
                "IM3": "IMPACT341", "IM5": "IMPACT410", "IM6": "IMPACT468", "IM7": "IMPACT505"}


def plot_patient(sample_id, true_type, top_adj, shap_all, out_png, model_name, n_show=20, prior_used=True):
    '''
    Per-patient SHAP bar plot (same layout as the GDD-ENS patient plots):
    top n_show features by |SHAP| for the predicted class, sorted by SHAP value
    (largest positive at the top), red = pushes toward the predicted class, blue = away.
    '''
    import re
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    sid = str(sample_id)
    m = re.match(r"^(P-\d+)-(.*)$", sid)
    patient, suffix = (m.group(1), m.group(2)) if m else (sid, "")
    pm = re.search(r"(XS\d|IM\d)$", sid)
    panel = PANEL_LABELS.get(pm.group(1), pm.group(1)) if pm else "unknown panel"

    top = shap_all.reindex(shap_all.Shapley_Value.abs().sort_values(ascending=False).index).head(n_show)
    top = top.sort_values("Shapley_Value")              # most negative at bottom, largest positive at top
    vals, names = top.Shapley_Value.to_numpy(), top.Feature.to_list()

    # fixed-height layout (inches): title, info box, bars, x-axis + legend
    title_h, box_h, bottom_h = 0.75, 1.75, 0.95
    bars_h = 0.36 * len(vals) + 0.3
    fig_h = title_h + box_h + bars_h + bottom_h
    fig, ax = plt.subplots(figsize=(7.5, fig_h))
    fig.subplots_adjust(left=0.30, right=0.96, bottom=bottom_h / fig_h, top=(bottom_h + bars_h) / fig_h)
    ax.barh(range(len(vals)), vals, color=[POS_COLOR if v >= 0 else NEG_COLOR for v in vals], height=0.72)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_ylim(-0.8, len(vals) - 0.2)
    ax.set_xlabel("SHAP value", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    (p1, c1), (p2, c2) = top_adj[0], top_adj[1]
    has_truth = isinstance(true_type, str) and true_type not in ("", "NA", "nan")
    match = ("CORRECT" if p1 == true_type else "INCORRECT") if has_truth else "N/A (no label)"
    info = (f"{suffix}   ({panel})\n"
            f"Pred 1:  {p1}  ({c1:.3f})\n"
            f"Pred 2:  {p2}  ({c2:.3f})\n"
            f"Original:  {true_type if has_truth else 'NA'}\n"
            f"Match:  {match}" + ("\n(after adaptive prior)" if prior_used else ""))
    ax_mid = (0.30 + 0.96) / 2
    fig.text(ax_mid, (bottom_h + bars_h + box_h / 2) / fig_h, info, ha="center", va="center", fontsize=9.5,
             fontweight="bold", color=TITLE_COLOR, linespacing=1.6,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f7f7f7", edgecolor=TITLE_COLOR, linewidth=1.4))

    fig.text(0.5, 1 - 0.1 / fig_h, f"Patient {patient}   |   Model: {model_name}\nTop {len(vals)} SHAP Features",
             ha="center", va="top", fontsize=13, fontweight="bold", color=TITLE_COLOR, linespacing=1.5)
    fig.legend(handles=[Patch(color=POS_COLOR), Patch(color=NEG_COLOR)],
               labels=["Positive SHAP  (pushes toward predicted class)",
                       "Negative SHAP  (pushes away from predicted class)"],
               loc="lower center", ncol=2, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    if out_png.endswith(".png"):
        fig.savefig(out_png[:-4] + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"plot saved: {out_png}", flush=True)


# ---------------------------------------------------------------- output
def fmt(v, round_int=4):
    return "{:.2e}".format(v) if abs(v) < 10 ** -(round_int - 1) and v != 0 else str(round(v, round_int))


def format_output(sample, top_adj, top_raw, probs_adj, ctypes, shap_top, base, sum_shap, prior_used):
    row = {"SAMPLE_ID": sample.get("SAMPLE_ID", "NA"),
           "Cancer_Type": sample.get("Cancer_Type", sample.get("CANCER_TYPE", "NA")),
           "Classification_Category": sample.get("Classification_Category", "NA")}
    for i, (ct, p) in enumerate(top_adj, 1):
        row[f"Pred{i}"], row[f"Conf{i}"] = ct, fmt(p)
    row["High_Confidence"] = top_adj[0][1] >= HIGH_CONF
    row["Prior_Applied"] = prior_used
    row["Raw_Pred1"], row["Raw_Conf1"] = top_raw[0][0], fmt(top_raw[0][1])
    row.update({ct: fmt(p, 6) for ct, p in zip(ctypes, probs_adj)})
    row["SHAP_Base_Value"] = fmt(base)
    row["SHAP_Sum"] = fmt(sum_shap)
    for i in range(10):
        if i < len(shap_top):
            row[f"Var{i+1}"], row[f"Imp{i+1}"] = shap_top.Shapley_Column[i], fmt(shap_top.Shapley_Value[i])
        else:
            row[f"Var{i+1}"], row[f"Imp{i+1}"] = "NA", "0"
    return pd.DataFrame([row])


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    torch.manual_seed(3407)
    np.random.seed(0)

    ap = argparse.ArgumentParser(description="Run the ACCESS classifier on a single sample")
    ap.add_argument("--input", required=True, help="Feature CSV with a SAMPLE_ID column")
    ap.add_argument("--out", required=True, help="Output CSV (one row)")
    ap.add_argument("--sample_id", default=None, help="Row to use if --input has several samples")
    ap.add_argument("--ensemble", default=DEFAULTS["ensemble"])
    ap.add_argument("--col_list", default=DEFAULTS["col_list"], help="Model features in model order")
    ap.add_argument("--labels_train", default=DEFAULTS["labels_train"], help="Training labels (class order)")
    ap.add_argument("--prior", default=DEFAULTS["prior"], help="Adaptive prior CSV; 'none' to skip")
    ap.add_argument("--background", default=DEFAULTS["background"], help="SHAP k-means background (.bz2)")
    ap.add_argument("--nsamples", type=int, default=500, help="Kernel SHAP samples (500 = batch runs)")
    ap.add_argument("--no_shap", action="store_true", help="Skip SHAP (prediction only, seconds instead of minutes)")
    ap.add_argument("--plot", default=None,
                    help="Per-patient SHAP plot (.png; a .pdf is written alongside). Default: <out>_shap.png")
    ap.add_argument("--n_show", type=int, default=20, help="Number of top SHAP features in the plot")
    ap.add_argument("--model_name", default="ACCESS-CLASSIFIER (M1)", help="Model name shown in the plot title")
    args = ap.parse_args()

    # inputs
    data = pd.read_csv(args.input, low_memory=False)
    if args.sample_id is not None:
        data = data[data["SAMPLE_ID"] == args.sample_id]
        if data.empty:
            raise ValueError(f"{args.sample_id} not found in {args.input}")
    elif len(data) > 1:
        raise ValueError(f"{args.input} has {len(data)} rows; pass --sample_id")
    sample = data.iloc[0]

    colnames = list(pd.read_csv(args.col_list)["columns"])
    ctypes = sorted(pd.read_csv(args.labels_train, index_col=0).Cancer_Type.unique())
    missing = [c for c in colnames if c not in data.columns]
    if missing:
        print(f"WARNING: {len(missing)} model features missing from input, set to 0: {missing[:10]}"
              f"{' ...' if len(missing) > 10 else ''}", flush=True)
    x = np.array([[float(sample[c]) if c in data.columns and pd.notna(sample[c]) else 0.0 for c in colnames]])

    prior_w = None
    if args.prior and args.prior.lower() != "none":
        prior = pd.read_csv(args.prior).set_index("Cancer_Type")["prior_access_over_impact"]
        no_prior = [c for c in ctypes if c not in prior.index]
        if no_prior:
            raise ValueError(f"No prior for classes {no_prior}")
        prior_w = prior.reindex(ctypes).to_numpy(dtype=float)

    model = torch.load(args.ensemble, map_location=device)
    model.eval()
    print(f"model loaded: {args.ensemble} | {len(colnames)} features | {len(ctypes)} classes", flush=True)

    # predict
    probs_raw = ensemble_probs(model, x)[0]
    probs_adj = ensemble_probs(model, x, prior_w)[0]
    top_raw, top_adj = top_k(probs_raw, ctypes), top_k(probs_adj, ctypes)
    print(f"{sample.get('SAMPLE_ID', 'NA')}: {top_adj[0][0]} ({top_adj[0][1]:.3f})"
          f"{' [prior]' if prior_w is not None else ''}; raw: {top_raw[0][0]} ({top_raw[0][1]:.3f})", flush=True)

    # SHAP
    if args.no_shap:
        shap_top, base, sum_shap = pd.DataFrame(columns=["Shapley_Column", "Shapley_Value"]), np.nan, np.nan
    else:
        background = joblib.load(args.background)
        if background.data.shape[1] != len(colnames):
            raise ValueError(f"Background has {background.data.shape[1]} features, model has {len(colnames)}")
        pred_ind = ctypes.index(top_adj[0][0])
        shap_top, base, sum_shap, shap_all = top_shap_single(model, x, pred_ind, colnames, background,
                                                             prior_w, args.nsamples)
        print(f"SHAP: base {base:.3f} + sum {sum_shap:.3f} = {base + sum_shap:.3f} "
              f"(Conf1 {top_adj[0][1]:.3f})", flush=True)
        for _, r in shap_top.iterrows():
            print(f"  {r.Shapley_Value:+.3f}  {r.Shapley_Column}", flush=True)
        plot_fn = args.plot or (args.out[:-4] if args.out.endswith(".csv") else args.out) + "_shap.png"
        plot_patient(sample.get("SAMPLE_ID", "NA"), sample.get("Cancer_Type", sample.get("CANCER_TYPE", "NA")),
                     top_adj, shap_all, plot_fn, args.model_name,
                     n_show=args.n_show, prior_used=prior_w is not None)

    out = format_output(sample, top_adj, top_raw, probs_adj, ctypes, shap_top, base, sum_shap,
                        prior_w is not None)
    out.to_csv(args.out, index=False)
    print(f"saved: {args.out}")
