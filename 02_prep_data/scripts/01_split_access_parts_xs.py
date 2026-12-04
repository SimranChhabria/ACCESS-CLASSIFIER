import os
import numpy as np
import pandas as pd

df_access = pd.read_csv("/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/01_extract_features/output/access_genomic_dedup_ft.csv")
#Divide 2 equal parts : ACCESS = stratify by gene_panel and cancer type
out_dir = "/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/02_prep_data/output"
os.makedirs(out_dir, exist_ok=True)

df_access = df_access.drop(columns=[c for c in df_access.columns if 'Unnamed' in c], errors='ignore')
df_access["strata"] = df_access["GENE_PANEL"] + "_" + df_access["Cancer_Type"]

rng = np.random.default_rng(42)
strata_counts = {s: [0, 0] for s in df_access["strata"].unique()}
ct_counts = {ct: [0, 0] for ct in df_access["Cancer_Type"].unique()}
strata_ct = dict(zip(df_access["strata"], df_access["Cancer_Type"]))
totals = [0, 0]
part = {}  # PATIENT_ID -> 0 / 1


def assign(patient_id, patient_strata):
    # Pick the part with fewer samples in this patient's strata; ties go to the part with fewer samples of the
    # cancer type (so a cancer type split across panels, e.g. one sample per panel, lands in both parts),
    # then to the smaller part overall, then random
    cost = [sum(strata_counts[s][k] for s in patient_strata) for k in (0, 1)]
    ct_cost = [sum(ct_counts[strata_ct[s]][k] for s in patient_strata) for k in (0, 1)]
    if cost[0] != cost[1]:
        k = int(np.argmin(cost))
    elif ct_cost[0] != ct_cost[1]:
        k = int(np.argmin(ct_cost))
    elif totals[0] != totals[1]:
        k = int(np.argmin(totals))
    else:
        k = int(rng.integers(2))
    part[patient_id] = k
    for s in patient_strata:
        strata_counts[s][k] += 1
        ct_counts[strata_ct[s]][k] += 1
    totals[k] += len(patient_strata)


# Step 1: patients with several rows (different cancer types) are placed first, as a unit, so they are never split
patient_strata = df_access.groupby("PATIENT_ID")["strata"].apply(list)
multi = patient_strata[patient_strata.str.len() > 1]
for pid in rng.permutation(multi.index):
    assign(pid, multi[pid])

# Step 2: single-row patients alternate within each stratum, so every stratum is split evenly (+/- 1)
single = patient_strata[patient_strata.str.len() == 1].str[0]
for s in rng.permutation(single.unique()):
    for pid in rng.permutation(single[single == s].index):
        assign(pid, [s])

df_access["part"] = df_access["PATIENT_ID"].map(part)

# Part 1 is always the part with the higher sample count
if totals[1] > totals[0]:
    df_access["part"] = 1 - df_access["part"]
access_part_1 = df_access[df_access["part"] == 0].drop(columns=["strata", "part"])
access_part_2 = df_access[df_access["part"] == 1].drop(columns=["strata", "part"])

#-- Print the stats ---#

print(f"ACCESS: {df_access.shape[0]} -> part 1: {access_part_1.shape[0]}, part 2: {access_part_2.shape[0]}")
print(f"Shared patients: {len(set(access_part_1['PATIENT_ID']) & set(access_part_2['PATIENT_ID']))}")

balance = pd.crosstab(df_access["strata"], df_access["part"]).rename(columns={0: "part_1", 1: "part_2"})
balance["diff"] = (balance["part_1"] - balance["part_2"]).abs()
print(f"Strata with |diff| > 1: {(balance['diff'] > 1).sum()} of {len(balance)}")
print(balance.to_string())

access_part_1.to_csv(f"{out_dir}/access_genomic_part_1_ft.csv", index=False)
access_part_2.to_csv(f"{out_dir}/access_genomic_part_2_ft.csv", index=False)
