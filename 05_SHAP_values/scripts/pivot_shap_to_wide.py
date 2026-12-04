# pivot_shap_to_wide.py
# Combine the chunked SHAP outputs of one run (shap_values<LABEL>_chunk<i>of<N>.csv) and pivot
# to wide: one row per sample, one column per feature (<feature>_shap_value).
#
# Rows are SAMPLE level (a few patients have >1 ACCESS sample); PATIENT_ID is added as a column.
#
# Usage:
#   python pivot_shap_to_wide.py --label ACCESS-PART2-TEST_M1-IMPACT-ACCESS-1-XS_AP \
#       --test_data /path/to/test_ft.csv --col_list /path/to/ft_colnames.csv

import argparse
import glob
import os
import re

import pandas as pd

META = ["True_Cancer_Type", "Pred_Class", "Pred_Prob", "Base_Value", "Prior_Applied"]

parser = argparse.ArgumentParser(description="Combine chunked SHAP outputs and pivot to one row per sample")
parser.add_argument("--label",     required=True, help="Run label used in generate_SHAP_values.py")
parser.add_argument("--in_dir",    default=".", help="Directory with the chunk files")
parser.add_argument("--test_data", default=None,
                    help="Test feature CSV; if given, checks every XS sample has SHAP values")
parser.add_argument("--col_list",  default=None,
                    help="Model feature list (CSV, 'columns'); if given, orders and checks feature columns")
parser.add_argument("--out",       default=None, help="Output CSV (default: shap_values<LABEL>_wide.csv)")
args = parser.parse_args()

# ---- Collect chunks ----
files = glob.glob(os.path.join(args.in_dir, f"shap_values{args.label}_chunk*of*.csv"))
files = [f for f in files if not f.endswith(".checkpoint.csv")]
if not files:
    raise FileNotFoundError(f"No chunk files for label {args.label} in {args.in_dir}")
n_chunks = {int(re.search(r"of(\d+)\.csv$", f).group(1)) for f in files}
if len(n_chunks) != 1:
    raise ValueError(f"Chunk files from different splits: of{sorted(n_chunks)}")
n_chunks = n_chunks.pop()
got = sorted(int(re.search(r"_chunk(\d+)of", f).group(1)) for f in files)
missing_chunks = sorted(set(range(n_chunks)) - set(got))
if missing_chunks:
    raise ValueError(f"Missing chunks {missing_chunks} of {n_chunks}")
leftover = glob.glob(os.path.join(args.in_dir, f"shap_values{args.label}_chunk*.checkpoint.csv"))
if leftover:
    print(f"⚠️ Checkpoint files still present (unfinished chunk?): {leftover}")
failed = glob.glob(os.path.join(args.in_dir, f"failed_samples{args.label}_chunk*.csv"))
if failed:
    print(f"⚠️ Failed-sample files present: {failed}")

files = sorted(files, key=lambda f: int(re.search(r"_chunk(\d+)of", f).group(1)))
long = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
print(f"✅ {len(files)} chunks, {len(long)} rows, {long.Sample_ID.nunique()} samples")

dups = long.duplicated(["Sample_ID", "Feature"])
if dups.any():
    raise ValueError(f"{dups.sum()} duplicated (Sample_ID, Feature) rows, e.g. "
                     f"{long.loc[dups, 'Sample_ID'].unique()[:5]}")

# ---- Pivot ----
wide = long.pivot(index="Sample_ID", columns="Feature", values="Shapley_Value")
if args.col_list is not None:
    cols = list(pd.read_csv(args.col_list)["columns"])
    if set(cols) != set(wide.columns):
        raise ValueError("Feature set in SHAP output differs from --col_list")
    wide = wide[cols]                                   # model feature order
wide.columns = [f"{c}_shap_value" for c in wide.columns]

meta_cols = [c for c in META if c in long.columns]
meta = long.groupby("Sample_ID", sort=False)[meta_cols].first()
meta["Sum_Shap"] = wide.sum(axis=1)
if "Base_Value" in meta:
    # additivity check: Base_Value + sum(SHAP) should equal Pred_Prob
    err = (meta["Base_Value"] + meta["Sum_Shap"] - meta["Pred_Prob"]).abs()
    print(f"✅ Additivity |base + sum(SHAP) - Pred_Prob|: max {err.max():.2e}, median {err.median():.2e}")

out = meta.join(wide)
out.insert(0, "PATIENT_ID", out.index.str.extract(r"^(P-\d+)", expand=False))
out = out.reset_index().rename(columns={"Sample_ID": "SAMPLE_ID"})

# ---- Completeness vs test set ----
if args.test_data is not None:
    test_ids = pd.read_csv(args.test_data, usecols=["SAMPLE_ID"]).SAMPLE_ID
    test_ids = set(test_ids[test_ids.str.contains("-XS", na=False)])
    missing = test_ids - set(out.SAMPLE_ID)
    extra = set(out.SAMPLE_ID) - test_ids
    print(f"✅ Test XS samples: {len(test_ids)} | with SHAP: {len(test_ids) - len(missing)} | "
          f"missing: {len(missing)} | not in test file: {len(extra)}")
    if missing:
        print(f"   missing e.g. {sorted(missing)[:10]}")

out_fn = args.out or os.path.join(args.in_dir, f"shap_values{args.label}.csv")
out.to_csv(out_fn, index=False)
print(f"✅ {out_fn}  ({out.shape[0]} rows x {out.shape[1]} cols; "
      f"{out.PATIENT_ID.nunique()} patients)")
