import pandas as pd

df_ACCESS_part_1 = pd.read_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/access_genomic_dedup_ft.csv")

access_cols = list(df_ACCESS_part_1.columns)

# Only read the ACCESS columns from IMPACT (the IMPACT table is ~1.7 GB)
impact_path = "/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/impact_genomic_dedup_ft.csv"
impact_cols = pd.read_csv(impact_path, nrows=0).columns
df_IMPACT = pd.read_csv(impact_path, usecols=[c for c in access_cols if c in impact_cols])

#---
# From IMPACT SAMPLES - drop all the IMPACT features that are missing from ACCESS (keep only the features that are present in ACCESS)
# From IMPACT SAMPLES - keep only the cancer types that are in ACCESS
# Merge both the dataframes
#----

# ACCESS features not generated for IMPACT (FGFR3_SV, STK11_SV, STK11_fusion) -> 0, so every ACCESS feature is kept
missing_cols = [c for c in access_cols if c not in impact_cols]
print(f"ACCESS features missing from IMPACT, filled with 0: {missing_cols}")
df_IMPACT = df_IMPACT.assign(**{c: 0 for c in missing_cols})[access_cols]

print(f"IMPACT: {df_IMPACT.shape}")

access_cancer_types = set(df_ACCESS_part_1["Cancer_Type"])
dropped_ct = df_IMPACT.loc[~df_IMPACT["Cancer_Type"].isin(access_cancer_types), "Cancer_Type"].value_counts()
df_IMPACT = df_IMPACT[df_IMPACT["Cancer_Type"].isin(access_cancer_types)]

print(f"IMPACT after keeping ACCESS cancer types: {df_IMPACT.shape} (dropped {dropped_ct.sum()} samples)")
print(dropped_ct.to_string())

# Merge both the dataframes
df_combined = pd.concat([df_IMPACT, df_ACCESS_part_1], ignore_index=True)

#-- Print the stats ---#

print(f"Combined: {df_combined.shape}")
print(f"Shared patients IMPACT/ACCESS: {len(set(df_IMPACT['PATIENT_ID']) & set(df_ACCESS_part_1['PATIENT_ID']))}")
print(df_combined.groupby("GENE_PANEL").size().to_string())

df_combined.to_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/02_prep_data/output_all/impact_access_ALL_ft.csv", index=False)
