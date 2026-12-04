"""Pull the ACCESS Cancer of Unknown Primary (CUP) samples, with every extracted feature.

CUP samples are mapped to Cancer_Type 'other' and dropped by filter_samples.py, so they are taken
from the unfiltered ACCESS feature table (access_genomic_ft_vaf.csv) by CANCER_TYPE.
All CUP samples are kept (no dedup, no zero-feature filter); n_genomic_features counts the non-zero
genomic features per sample (same categories as the zero-feature filter in filter_samples.py) so
samples with no signal can be flagged downstream.
"""
import pandas as pd

OUT = "/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output"
CAT = "/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/access_ft/feature_categories_ACCESS.csv"
GENOMIC = ['Gene Specific Hotspot', 'Allele Specific Hotspot', 'Any Mutation', 'Truncating Mutation',
           'Promoter Mutation', 'Oncogenic Mutation', 'Focal Copy Number', 'Other (Pathway)',
           'Signature Calculation', 'Substitution Count', 'Intergenic Fusion', 'Intragenic Fusion']

df = pd.read_csv(f"{OUT}/access_genomic_ft_vaf.csv", low_memory=False)
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
cup = df[df["CANCER_TYPE"] == "Cancer of Unknown Primary"].copy()

cat = pd.read_csv(CAT)
genomic = [c for c in cat.loc[cat["annotation"].isin(GENOMIC), "col_name"] if c in cup.columns]
cup["n_genomic_features"] = cup[genomic].gt(0).sum(axis=1)

print(f"ACCESS samples: {len(df):,}  CUP samples: {len(cup):,}  patients: {cup['PATIENT_ID'].nunique():,}")
print(cup["CANCER_TYPE_DETAILED"].value_counts().to_string())
print(cup["Classification_Category"].value_counts().to_string())
print(cup["GENE_PANEL"].value_counts().to_string())
print(f"CUP samples with zero genomic features: {(cup['n_genomic_features'] == 0).sum()}")

cup.to_csv(f"{OUT}/access_genomic_cup_ft.csv", index=False)
print(f"saved: {OUT}/access_genomic_cup_ft.csv  ({cup.shape[1]} columns)")
