"""Adaptive prior for M1-IMPACT-ACCESS-ALL-XS.

Same definition as adaptive_prior.py (prior = ACCESS proportion / IMPACT proportion per cancer type,
IMPACT restricted to the cancer types present in ACCESS), but ACCESS = every ACCESS sample the ALL
model was trained on (access_genomic_dedup_ft.csv) instead of ACCESS part 1 only.
The ACCESS VALIDATION samples are not used.
"""
import argparse

import pandas as pd

from plot_model_metrics_ALL import PRIOR_FILE

BASE = "/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output"

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--impact", default=f"{BASE}/impact_genomic_dedup_ft.csv")
p.add_argument("--access", default=f"{BASE}/access_genomic_dedup_ft.csv")
p.add_argument("-o", "--out", default=PRIOR_FILE)
a = p.parse_args()

impact = pd.read_csv(a.impact, usecols=["Cancer_Type"])["Cancer_Type"]
access = pd.read_csv(a.access, usecols=["Cancer_Type"])["Cancer_Type"]
impact = impact[impact.isin(set(access))]

df = pd.DataFrame({
    "count_impact": impact.value_counts(),
    "proportion_impact": impact.value_counts(normalize=True),
    "count_access": access.value_counts(),
    "proportion_access": access.value_counts(normalize=True),
}).dropna().rename_axis("Cancer_Type")
df[["count_impact", "count_access"]] = df[["count_impact", "count_access"]].astype(int)
df["prior_access_over_impact"] = df["proportion_access"] / df["proportion_impact"]
df = df.sort_values("count_impact", ascending=False)
df.to_csv(a.out)
print(f"IMPACT n={len(impact):,}  ACCESS n={len(access):,}  cancer types={len(df)}")
print(df.round(4).to_string())
print(f"saved: {a.out}")
