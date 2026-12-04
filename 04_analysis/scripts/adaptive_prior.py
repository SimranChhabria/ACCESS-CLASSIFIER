import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

df_IMPACT     = pd.read_csv("/data1/morrisq/chhabrs1//ACCESS-CLASSIFIER/01_extract_features/output/impact_genomic_dedup_ft.csv")
df_ACCESS     = pd.read_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/02_prep_data/output/access_genomic_part_1_ft.csv")

#Keep only the cancer types that are present in ACCESS from IMPACT
access_types = df_ACCESS["Cancer_Type"].unique()
df_IMPACT = df_IMPACT[df_IMPACT["Cancer_Type"].isin(access_types)]

counts = df_IMPACT["Cancer_Type"].value_counts()
proportions = df_IMPACT["Cancer_Type"].value_counts(normalize=True)

df_impact_result = (
    counts
    .to_frame("count")
    .join(proportions.rename("proportion"))
)

print(df_impact_result)

counts = df_IMPACT["Cancer_Type"].value_counts()
proportions = df_IMPACT["Cancer_Type"].value_counts(normalize=True)

df_impact_result = (
    counts
    .to_frame("count")
    .join(proportions.rename("proportion"))
)

print(df_impact_result)

counts = df_ACCESS["Cancer_Type"].value_counts()
proportions = df_ACCESS["Cancer_Type"].value_counts(normalize=True)

df_access_result = (
    counts
    .to_frame("count")
    .join(proportions.rename("proportion"))
)

print(df_access_result)

df_impact_result = df_impact_result.rename(columns={"count": "count_impact","proportion":"proportion_impact"})
df_access_result = df_access_result.rename(columns={"count": "count_access","proportion":"proportion_access"})

df_merge = pd.merge(df_impact_result,df_access_result, on= "Cancer_Type")


df_merge["prior_access_over_impact"] = (
    df_merge["proportion_access"] / df_merge["proportion_impact"]
)
print(df_merge.head())
df_merge.to_csv("cancer_type_prior_36.csv")