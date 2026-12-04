# generate_background.py
import numpy as np
import pandas as pd
import shap
import joblib
import argparse


def generate_background(train_x, n_clusters, save_link):
    """
    Generate SHAP background using weighted k-means from training data.
    shap.kmeans snaps each centroid coordinate to the nearest observed value,
    so binary features stay 0/1; weights = cluster sizes.
    """
    print(f"🎯 Generating k-means background with {n_clusters} clusters from {train_x.shape[0]} samples...")
    background = shap.kmeans(train_x, n_clusters)
    joblib.dump(background, save_link, compress=('bz2', 3))
    print(f"✅ Background saved to {save_link} ({background.data.shape})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SHAP background from training data")
    parser.add_argument("--train_data", required=True,
                        help="Labelled training CSV (rows the model was trained on, with SAMPLE_ID)")
    parser.add_argument("--data",       required=True,
                        help="Feature CSV the model was trained on (ft_train_*.csv); its header "
                             "defines the model features and their order")
    parser.add_argument("--col_list_out", required=True,
                        help="Where to write the feature list (CSV, 'columns' column). Pass this "
                             "same file as --col_list to generate_SHAP_values.py")
    parser.add_argument("--output",     required=True, help="Output file for k-means background (.bz2)")
    parser.add_argument("--panel",      default=None, choices=["XS", "IM"],
                        help="Restrict background to XS (ACCESS) or IM (IMPACT) samples only. "
                             "Omit to use all samples.")
    parser.add_argument("--n_clusters", type=int, default=100, help="Number of k-means centroids")
    args = parser.parse_args()

    # Feature list, in model order (header of the model's training feature file)
    col_list = list(pd.read_csv(args.data, index_col=0, nrows=0).columns)
    print(f"✅ Number of features: {len(col_list)}")
    pd.DataFrame({"columns": col_list}).to_csv(args.col_list_out, index=False)
    print(f"✅ Feature list saved to {args.col_list_out}")

    df_train = pd.read_csv(args.train_data, index_col=0, low_memory=False)
    print(f"✅ Training data loaded: {len(df_train)} total samples")

    if args.panel is not None:
        if "SAMPLE_ID" not in df_train.columns:
            raise ValueError("--panel filter requires a SAMPLE_ID column in the training CSV")
        mask = df_train["SAMPLE_ID"].str.contains(f"-{args.panel}", na=False)
        df_train = df_train[mask]
        print(f"✅ Filtered to {args.panel} samples: {len(df_train)} samples remaining")
        if len(df_train) == 0:
            raise ValueError(f"No samples found matching panel '{args.panel}'.")

    missing = [c for c in col_list if c not in df_train.columns]
    if missing:
        raise ValueError(f"{len(missing)} model features missing from training data, e.g. {missing[:10]}")

    # Exact model column order; astype(float) fails loudly on a non-numeric column
    # instead of silently dropping it and shifting every later feature
    train_x = df_train[col_list].astype(float).fillna(0).to_numpy()
    print(f"✅ Background source matrix: {train_x.shape}")

    generate_background(train_x, args.n_clusters, args.output)
