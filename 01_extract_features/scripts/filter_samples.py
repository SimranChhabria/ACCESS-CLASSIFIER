import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

#-- Step 01: Filter IMPACT samples--#
#-- Removing other cacncer types
#-- Removing low tumor content samples 
#-- 

df_impact = pd.read_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/impact_genomic_ft_vaf.csv", sep = ",")

#-- remove cancer types as others:
df_impact = df_impact[df_impact['Cancer_Type'] != 'other']
print(f"Samples after removing 'other' cancer type: {len(df_impact)}")

#---Remove low content samples :
df_impact = df_impact[df_impact['Classification_Category'] != 'low_genomic_content']
print(f"Samples after removing low genomic content: {len(df_impact)}")

df_impact.to_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/impact_genomic_filt_ft.csv", index=False)


#-- Step 02: Filter ACCESS samples --#
#-- Removing all the samples with zero genomic features 

categories = pd.read_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/access_ft/feature_categories_ACCESS.csv", sep = ",")

relevant_features = categories[
    categories['annotation'].isin([
        'Gene Specific Hotspot',
        'Allele Specific Hotspot',
        'Any Mutation',
        'Truncating Mutation',
        'Promoter Mutation',
        'Oncogenic Mutation',
        'Focal Copy Number',
        'Other (Pathway)', 
        'Signature Calculation',
        'Substitution Count',
        'Intergenic Fusion',
        'Intragenic Fusion'
    ])
]['col_name'].tolist()

df_access = pd.read_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/access_genomic_ft_vaf.csv", sep = ",")
# Count how many of these features are present (i.e., not null/zero) for each patient
feature_counts_per_patient = df_access[relevant_features].gt(0).sum(axis=1)

patient_category_df = pd.DataFrame({
    'PATIENT_ID': df_access['SAMPLE_ID'],
    'CATEGORY': df_access['Classification_Category'],
    'Feature_Count': feature_counts_per_patient
})

zero_feature_patients = patient_category_df[patient_category_df['Feature_Count'] == 0]['PATIENT_ID'].nunique()
print(f"Number of patients with zero feature count: {zero_feature_patients}")

filtered_patient_df = patient_category_df[patient_category_df['Feature_Count'] > 0]
print(f"Number of patients after filtering out zeros: {len(filtered_patient_df)}")
print(f"Number of patients removed (with zero counts): {len(patient_category_df) - len(filtered_patient_df)}")

df_access = df_access[df_access['SAMPLE_ID'].isin(filtered_patient_df['PATIENT_ID'])]

#-- remove cancer types as others:
df_access = df_access[df_access['Cancer_Type'] != 'other']
print(f"Samples after removing 'other' cancer type: {len(df_access)}")
df_access.to_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/access_genomic_filt_ft.csv", index=False)


#-- Step 03: Deduplication 
#-- Removing ACCESS samples from IMPACT data
#-- Removing duplicates from the dataset (keeping the sample with max vaf)


df_ACCESS = pd.read_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/access_genomic_filt_ft.csv")
df_IMPACT = pd.read_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/impact_genomic_filt_ft.csv")
df_val = pd.read_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/MSK-ACCESS-NEW-VALIDATION-TEST.csv")


# max_vaf recompute it from the MAF the same way: max t_alt/(t_alt+t_ref) over SOMATIC mutations
maf = pd.read_table(
    "/data1/morrisq/chhabrs1/data/msk-impact/msk_solid_heme/data_mutations_extended.txt",
    skiprows=1,
    usecols=["Tumor_Sample_Barcode", "t_alt_count", "t_ref_count", "Mutation_Status"],
)
maf = maf.rename({"Tumor_Sample_Barcode": "SAMPLE_ID"}, axis=1)
maf = maf[maf.Mutation_Status == "SOMATIC"]
maf = maf.assign(t_var_freq=maf.t_alt_count / (maf.t_alt_count + maf.t_ref_count))

df_vaf = maf.groupby("SAMPLE_ID")["t_var_freq"].max().reset_index()
df_vaf.columns = ["SAMPLE_ID", "max_vaf"]


def keep_highest_vaf(df):
    """Keep one row per (PATIENT_ID, Cancer_Type): highest max_vaf, ties broken by SAMPLE_ID.
    Samples with no somatic calls get max_vaf 0, as in purity_est."""
    df = df.merge(df_vaf, on="SAMPLE_ID", how="left")
    df["max_vaf"] = df["max_vaf"].fillna(0)
    return (
        df
        .sort_values(["max_vaf", "SAMPLE_ID"], ascending=[False, True], kind="stable")
        .drop_duplicates(subset=["PATIENT_ID", "Cancer_Type"], keep="first")
        .drop(columns="max_vaf")
    )

    
#---- ACCESS deduplication ----#
#--- Remove validation data (before dedup, so the validation set stays intact) ---#

#-- If sample_ID in validation dataframe = save everything from df_ACCESS as access_genomic_validation_ft_0923.csv
val_mask = df_ACCESS["SAMPLE_ID"].isin(df_val["SAMPLE_ID"])
access_val = df_ACCESS[val_mask]

# Also drop other samples from validation patients so they don't leak into training
access_nonval = df_ACCESS[~val_mask & ~df_ACCESS["PATIENT_ID"].isin(access_val["PATIENT_ID"])]

print(f"Validation samples in df_val: {df_val.shape[0]}, found in ACCESS: {access_val.shape[0]}")
print(f"Non-validation ACCESS: {access_nonval.shape[0]} (dropped {(~val_mask).sum() - access_nonval.shape[0]} rows sharing a patient with validation)")

access_val.to_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/access_genomic_validation_ft.csv")

#--- Dedup the remaining ACCESS samples ---#

# Priority goes to the sample with higher max_vaf (train/low_genomic_content is just max_vaf >= / < 0.05,
# so this still prefers train samples and also resolves ties within a category)
deduped_ct = keep_highest_vaf(access_nonval)
print(deduped_ct.shape)

deduped_ct.to_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/access_genomic_dedup_ft.csv")


#---- IMPACT deduplication ----#
# - Step 1: Remove all the patient IDs from IMPACT that are in ACCESS (including validation patients) --#

access_patients = set(df_ACCESS["PATIENT_ID"])
impact_patients = set(df_IMPACT["PATIENT_ID"])

overlap_ids = access_patients.intersection(impact_patients)
print(f"IMPACT patients also in ACCESS: {len(overlap_ids)}")


IMPACT_filtered = df_IMPACT[
    ~df_IMPACT["PATIENT_ID"].isin(overlap_ids)
]

print(IMPACT_filtered.head())
print(IMPACT_filtered.shape)


#-- Step 2: Keep one entry for "PATIENT_ID" and "CANCER_TYPE" - priority goes to sample id with higher vaf

dupes_mask = IMPACT_filtered.duplicated(subset=["PATIENT_ID", "Cancer_Type"], keep=False)
dupes_full = IMPACT_filtered[dupes_mask].sort_values(["PATIENT_ID", "Cancer_Type"])

# Print the duplicated SAMPLE_ID : Cancer_Type pairs
print("Duplicated SAMPLE_ID : Cancer_Type")
print(dupes_full[["SAMPLE_ID", "PATIENT_ID", "Cancer_Type"]].to_string(index=False))

print(f"\nFull dataframe of duplicated rows ({dupes_full.shape[0]} rows):")
print(dupes_full)

# Merge dupes_full with df_vaf to get max_vaf values
dupes_with_vaf = dupes_full.merge(
    df_vaf[["SAMPLE_ID", "max_vaf"]],
    on="SAMPLE_ID",
    how="left"
)

print(f"Shape: {dupes_with_vaf.shape}")
print(dupes_with_vaf[["SAMPLE_ID", "PATIENT_ID", "Cancer_Type", "max_vaf"]].sort_values(["PATIENT_ID", "Cancer_Type"]))

# Keep the highest max_vaf sample per (PATIENT_ID, Cancer_Type)
keep_ids = keep_highest_vaf(dupes_full)["SAMPLE_ID"]
IMPACT_deduped = IMPACT_filtered[~dupes_mask | IMPACT_filtered["SAMPLE_ID"].isin(keep_ids)]
print(f"IMPACT after dedup: {IMPACT_deduped.shape} (removed {IMPACT_filtered.shape[0] - IMPACT_deduped.shape[0]} lower-VAF duplicates)")

IMPACT_deduped.to_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/impact_genomic_dedup_ft.csv")
