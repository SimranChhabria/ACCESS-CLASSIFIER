import argparse
import hashlib
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder


def hash_array(arr):
    return hashlib.md5(arr.tobytes()).hexdigest()


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--data_dir", required=True)
    parser.add_argument("-l", "--label", default="")
    parser.add_argument("-f", "--fold", type=int, default=0)

    args = parser.parse_args()

    label = f"_{args.label}" if args.label else ""

    print("\nLoading data...")

    data_train = pd.read_csv(
        f"{args.data_dir}/ft_train{label}.csv",
        index_col=0
    )

    labels_train = pd.read_csv(
        f"{args.data_dir}/labels_train{label}.csv",
        index_col=0
    ).Cancer_Type

    print("\nDataset summary")
    print("-" * 60)
    print("Samples :", len(data_train))
    print("Features:", data_train.shape[1])
    print("Classes :", labels_train.nunique())

    print("\nOverall class distribution")
    print(Counter(labels_train))

    n_splits = 10

    sss = StratifiedShuffleSplit(
        n_splits=n_splits,
        random_state=0
    )

    train_indices = []
    val_indices = []

    for tr, va in sss.split(data_train, labels_train):
        train_indices.append(tr)
        val_indices.append(va)

    print("\nFold summary")
    print("=" * 80)

    for i in range(n_splits):

        train_hash = hash_array(train_indices[i])
        val_hash = hash_array(val_indices[i])

        print(f"\nFOLD {i}")
        print("-" * 60)

        print("Train size:", len(train_indices[i]))
        print("Val size  :", len(val_indices[i]))

        print("Train hash:", train_hash)
        print("Val hash  :", val_hash)

        print("Train head:", train_indices[i][:10])
        print("Val head  :", val_indices[i][:10])

    print("=" * 80)

    fold = args.fold

    print(f"\nDetailed inspection of fold {fold}")
    print("=" * 80)

    tr_idx = train_indices[fold]
    va_idx = val_indices[fold]

    X_train = data_train.iloc[tr_idx]
    X_val = data_train.iloc[va_idx]

    y_train_raw = labels_train.iloc[tr_idx]
    y_val_raw = labels_train.iloc[va_idx]

    print("\nShapes")
    print("Train:", X_train.shape)
    print("Val  :", X_val.shape)

    print("\nTrain class distribution")
    print(Counter(y_train_raw))

    print("\nVal class distribution")
    print(Counter(y_val_raw))

    encoder = LabelEncoder()

    encoder.fit(labels_train)

    y_train = encoder.transform(y_train_raw)
    y_val = encoder.transform(y_val_raw)

    print("\nLabel encoder classes")
    print("-" * 60)

    for i, cls in enumerate(encoder.classes_):
        print(f"{i:2d} -> {cls}")

    print("\nEncoded train labels")
    print(np.unique(y_train))

    print("\nEncoded val labels")
    print(np.unique(y_val))

    print("\nFeature statistics")
    print("-" * 60)

    print("Train min :", np.min(X_train.values))
    print("Train max :", np.max(X_train.values))
    print("Train mean:", np.mean(X_train.values))
    print("Train std :", np.std(X_train.values))

    print("\nMissing values")
    print("Train:", np.isnan(X_train.values).sum())
    print("Val  :", np.isnan(X_val.values).sum())

    print("Rows with NaNs:",
      np.isnan(X_train.values).any(axis=1).sum())

    print("Columns with NaNs:",
      np.isnan(X_train.values).any(axis=0).sum())

    print("\nFinished.")

    nan_cols = X_train.columns[
    np.isnan(X_train.values).any(axis=0)
    ]

    print(nan_cols.tolist()[:50])


if __name__ == "__main__":
    main()