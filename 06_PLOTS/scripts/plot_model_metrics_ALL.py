"""Model-set config for M1-IMPACT-ACCESS-ALL-XS (trained on IMPACT + all ACCESS, tested on ACCESS VALIDATION).

Drop-in replacement for the MODELS / DATASETS / load_preds of plot_model_metrics_M1; selected with
`-m ALL` in plot_model_metrics_M1.py, plot_confusion_matrix.py, plot_adaptive_prior.py and
plot_ap_precision_recall.py.
"""
import os

import pandas as pd

from plot_model_metrics_M1 import BASE, PANEL_LABELS, METRIC_COLS, MODEL_COLORS  # noqa: F401 (re-exported)

MODELS = {
    "M1 ALL (XS)": "M1-IMPACT-ACCESS-ALL-XS",
}

DATASETS = {
    "ACCESS-VALIDATION": "{m}-ACCESS-VALIDATION-OUT.csv",
}

PRED_DIR = os.path.join(BASE, "04_analysis", "output_all")
PRIOR_FILE = os.path.join(PRED_DIR, "cancer_type_prior_ALL.csv")


def load_preds(model_dir, fname):
    path = os.path.join(PRED_DIR, fname.format(m=model_dir))
    if not os.path.exists(path):
        print(f"  [skip] missing: {path}")
        return None
    df = pd.read_csv(path)
    df = df[df["Cancer_Type"].notna()].copy()
    df["Conf1"] = pd.to_numeric(df["Conf1"], errors="coerce")
    df["Panel"] = df["SAMPLE_ID"].str.extract(r"-(XS\d+|IM\d+)$", expand=False)
    return df
